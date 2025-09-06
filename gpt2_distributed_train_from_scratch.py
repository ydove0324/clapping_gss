import logging
import math
import os
import sys
from dataclasses import dataclass, field
from itertools import chain
from typing import Optional

import datasets
import evaluate
import torch
from datasets import load_dataset
import datetime
import torch.nn.functional as F
import torch.distributed as dist
import time


import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    is_torch_tpu_available,
    set_seed,
)
from transformers.testing_utils import CaptureLogger
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import check_min_version, send_example_telemetry
from transformers.utils.versions import require_version

from compressor.compressor import Compressor
from compressor.compress_methods import compress_topk, quantize_dequantize_ACSGD

import json
import yaml
from dataset.wikitext import LazyWikitext, AQSGD_Wikitext, LargeBatchWikitext
import torch.distributed as dist
from monitor_logger import monitor
CONFIG_COMPRESSION_LAYERS = [4, 8]

from tqdm import tqdm

def load_config(config_path="gpt2_train_from_scratch_config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_monitor(config):
    wandb_config = config.get('wandb', {})
    use_wandb = config.get('use_wandb', False)
    
    wandb_run_name = wandb_config.get('name', 'default-run')
    project_name = wandb_config.get('project', 'gpt2-compression')
    
    monitor.setup(
        exp_name=wandb_run_name,
        use_wandb=use_wandb,
        project_name=project_name,
        log_dir="log"
    )
    
    return wandb_run_name

def create_compression_hook(layer_idx, layer_config):
    compressor = None
    
    def compression_hook(module, input_tensor, output):
        nonlocal compressor
        if compressor is None:
            compressor = Compressor(
                input_shape=output[0].shape,  
                forward=layer_config['forward'],
                forward_params=layer_config['forward-params'],
                backward=layer_config['backward'],
                backward_params=layer_config['backward-params'],
                forward_EF=layer_config['forward-EF'],
                backward_EF=layer_config['backward-EF'],
                forward_EF_method=layer_config['forward-EF-method'],
                backward_EF_method=layer_config['backward-EF-method']
            )
        
        
        indices = getattr(module, 'current_indices', None)
        
        
        compressed = compressor(output[0], indices=indices)

        return (compressed,)
    
    return compression_hook

def create_sparse_hook(layer_idx, alpha=0.9):
    def sparse_log_hook(module, grad_input, grad_output):
        grad_tensor = grad_output[0].clone()  
        # print(f"grad_tensor: {grad_tensor.dtype}")
        
        
        flattened_tensor = grad_tensor.abs().reshape(-1)
        
        
        sorted_values, _ = torch.sort(flattened_tensor, descending=True)
        
        
        cumsum = torch.cumsum(sorted_values, dim=0)
        total_sum = cumsum[-1]
        
        
        ratio = cumsum / total_sum
        k = torch.sum(ratio < alpha) + 1
        
        
        monitor.log_metrics({
            f"train/layer_{layer_idx}_{alpha}_grad_sparsity": k.item()/flattened_tensor.numel()
        })
        
        return grad_input 

    return sparse_log_hook

def create_low_rank_hook(layer_idx):
    def low_rank_hook(module, grad_input, grad_output):
        grad_tensor = grad_output[0].clone()  
        batch_size, seq_len = grad_tensor.shape[:2]
        
        
        thresholds = [0.2, 0.5, 0.8, 0.9, 0.95, 0.99]
        threshold_sums = {t: 0.0 for t in thresholds}
        valid_count = 0
        
        
        for b in range(batch_size):
            grad_matrix = grad_tensor[b]
            try:
                U, S, V = torch.linalg.svd(grad_matrix, full_matrices=False)
                
                cumsum_singular_values = torch.cumsum(S, dim=0)
                total_singular_value = torch.sum(S)
                singular_ratios = cumsum_singular_values / total_singular_value
                
                for threshold in thresholds:
                    k = torch.sum(singular_ratios < threshold) + 1
                    rank_ratio = k.item() / seq_len
                    threshold_sums[threshold] += rank_ratio
                
                valid_count += 1
                    
            except RuntimeError as e:
                print(f"SVD computation failed: {e}")
                continue
        
        if valid_count > 0:
            metrics_dict = {
                f"train/layer_{layer_idx}_grad_rank_ratio_{threshold}": threshold_sums[threshold] / valid_count
                for threshold in thresholds
            }
            monitor.log_metrics(metrics_dict)
        
        return grad_input
    
    return low_rank_hook

class CustomTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compression_hooks = {}
        self.sparse_hooks = {}
        self.hook_handles = []
        self._apply_compression_hooks()
        #self._apply_sparse_hooks()
        #self._apply_low_rank_hooks()
    def _apply_compression_hooks(self):
        config = load_config()
        
        for layer_name, layer_config in config['compression_config'].items():
            layer_idx = layer_config['layer_idx']
            if layer_idx not in self.compression_hooks:
                hook_fn = create_compression_hook(layer_idx, layer_config)
                self.compression_hooks[layer_idx] = hook_fn
            
            handle = self.model.transformer.h[layer_idx].register_forward_hook(
                self.compression_hooks[layer_idx]
            )
            self.hook_handles.append(handle)
            print(f'Applied compression to layer {layer_idx}')
    def _apply_sparse_hooks(self):
        layer_idxs = [5]
        alphas = [0.9, 0.99, 0.5, 0.6, 0.8]
        for layer_idx in layer_idxs:
            for alpha in alphas:
                handle = self.model.transformer.h[layer_idx].register_backward_hook(
                    create_sparse_hook(layer_idx, alpha)
                )
                self.hook_handles.append(handle)
                print(f'Applied sparse gradient hook to layer {layer_idx} with alpha {alpha}')
    def _apply_low_rank_hooks(self):
        layer_idxs = [5]
        for layer_idx in layer_idxs:
            handle = self.model.transformer.h[layer_idx].register_backward_hook(
                create_low_rank_hook(layer_idx)
            )
            self.hook_handles.append(handle)
            print(f'Applied low rank gradient hook to layer {layer_idx}')
    
    def _remove_compression_hooks(self):
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []
        print('Removed all compression hooks')
    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # Remove compression hooks before evaluation
        self._remove_compression_hooks()
        torch.cuda.empty_cache()
        
        # Ensure all processes are synced before evaluation
        if dist.is_initialized():
            dist.barrier()
        
        try:
            # Get eval dataset
            eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
            
            # Create eval dataloader
            eval_dataloader = self.get_eval_dataloader(eval_dataset)
            
            # Initialize metrics
            total_loss = torch.tensor(0.0, device=self.args.device)
            total_samples = torch.tensor(0, device=self.args.device)
            total_correct = torch.tensor(0.0, device=self.args.device)
            total_tokens = torch.tensor(0.0, device=self.args.device)
            
            # Set model to eval mode
            self.model.eval()
            
            # Only show progress bar on main process
            is_main_process = dist.get_rank() == 0
            progress_bar = tqdm(
                eval_dataloader,
                desc="Evaluating",
                disable=not is_main_process
            )
            
            with torch.no_grad():
                for step, inputs in enumerate(progress_bar):
                    # Move inputs to device
                    inputs = self._prepare_inputs(inputs)
                    
                    # Forward pass
                    outputs = self.model(**inputs)
                    loss = outputs.loss
                    logits = outputs.logits
                    
                    # Update loss metrics
                    batch_size = inputs["input_ids"].size(0)
                    total_loss += loss.detach() * batch_size
                    total_samples += batch_size
                    
                    # Calculate accuracy
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = inputs["labels"][..., 1:].contiguous()
                    predictions = shift_logits.argmax(dim=-1)
                    mask = shift_labels != -100  # Ignore padding tokens
                    correct = (predictions == shift_labels) & mask
                    total_correct += correct.sum()
                    total_tokens += mask.sum()
                    
                    # Clear cache periodically
                    if step % 100 == 0:
                        torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            
            # Aggregate metrics across all processes
            if dist.is_initialized():
                # print("dist rank", dist.get_rank(),"loss", total_loss,"samples", total_samples)
                dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
                dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)
                dist.barrier()
            
            # Calculate final metrics
            eval_loss = (total_loss / total_samples).item()
            
            try:
                eval_perplexity = math.exp(eval_loss)
            except OverflowError:
                eval_perplexity = float("inf")
            
            # Calculate accuracy
            eval_accuracy = (total_correct / total_tokens).item()
            
            # Create metrics dict
            metrics = {
                f"{metric_key_prefix}/loss": eval_loss,
                f"{metric_key_prefix}/perplexity": eval_perplexity,
                f"{metric_key_prefix}/accuracy": eval_accuracy,
            }
            if dist.get_rank() == 0:
                print(f"metrics: {metrics}")
            
            # Log metrics
            monitor.log_metrics(metrics)
            
            # Clear cache
            torch.cuda.empty_cache()
            
            return metrics
            
        finally:
            # Ensure hooks are reapplied even if error occurs
            if dist.is_initialized():
                dist.barrier()
            self._apply_compression_hooks()
            self.model.train()  # Set model back to training mode

    def get_train_dataloader(self):
        """
        Override to add indices to the dataloader
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        
        # Modify the data collator to handle indices
        original_collator = data_collator
        def indexed_collator(features):
            batch = original_collator(features)
            if isinstance(features[0], dict) and "indices" in features[0]:
                batch["indices"] = [int(f["indices"]) for f in features]
            return batch
        
        self.data_collator = indexed_collator
        
        return super().get_train_dataloader()
    
    def training_step(self, model, inputs,*args, **kwargs):
        indices = inputs.pop('indices', None)
        # print(f"indices: {indices} rank: {dist.get_rank()}")
        if indices is not None:
            for layer_idx in self.compression_hooks.keys():
                setattr(self.model.transformer.h[layer_idx], 'current_indices', indices)
        outputs = super().training_step(model, inputs, *args, **kwargs)
        
        
        if indices is not None:
            for layer_idx in self.compression_hooks.keys():
                delattr(self.model.transformer.h[layer_idx], 'current_indices')
        
        return outputs
def init_process_group():
    os.environ['NCCL_SOCKET_TIMEOUT'] = '1200'  
    os.environ['NCCL_IB_TIMEOUT'] = '1200'
    os.environ['NCCL_DEBUG'] = 'INFO' 
    rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", -1))
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        timeout=datetime.timedelta(seconds=1200),
        world_size=world_size,
        rank=rank
    )

def main():
    init_process_group()
    config = load_config()
    print("config",config["training"])
    # Setup monitor
    wandb_run_name = setup_monitor(config)
    
    # Create trainer config
    trainer_config = create_trainer_config(wandb_run_name, config, config['use_wandb'])
    
    # Run CLM training
    run_clm()
    
    # Update monitor config if using wandb
    if config['use_wandb']:
        compressed_layers = [int(layer["layer_idx"]) 
                           for layer in config['compression_config'].values()]
        monitor.update_config({
            "compression": config['compression_config'],
            "compression/compressed_layers": CONFIG_COMPRESSION_LAYERS
        })
        monitor.finish()

def create_trainer_config(wandb_run_name, config, use_wandb=True):
    
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    trainer_config = {
        "local_rank": local_rank,  
        "model_name_or_path": None,  
        "model_type": "gpt2",  
        "dataset_name": "Skylion007/openwebtext",  
        "tokenizer_name": "gpt2", 
        "dataset_config_name": None,
        "gradient_checkpointing": True, 
        "per_device_train_batch_size": config['training']['batch_size'],
        "per_device_eval_batch_size": 4,
        "do_train": "True",
        "do_eval": "True",
        "output_dir": config["output_dir"],
        "overwrite_output_dir": False,
        "max_eval_samples": 500000,
        "seed": 555,
        "num_train_epochs": config['training']['epochs'],
        "evaluation_strategy": "steps",
        "eval_steps": 5e3,
        "logging_steps": 100,
        "save_steps": 5e3,
        "save_total_limit": 2,
        "learning_rate": config['training']['learning_rate'],  
        "warmup_steps": 2000,
        "weight_decay": 0.1,   
        "max_grad_norm": 2.0,   
        "lr_scheduler_type": "cosine",  
        "run_name": wandb_run_name,
        "report_to": "wandb" if use_wandb else "none",
        "remove_unused_columns": False,
        "block_size": 1024,     
        "ddp_find_unused_parameters": False,
        "ddp_backend": "nccl",
    }
    if local_rank == 0:
        with open("config.json", "w") as fp:
            json.dump(trainer_config, fp)
    
    return trainer_config

def run_clm(config_path="config.json"):

  # Will error if the minimal version of Transformers is not installed. Remove at your own risks.
  check_min_version("4.27.0")

  require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/language-modeling/requirements.txt")

  logger = logging.getLogger(__name__)


  MODEL_CONFIG_CLASSES = list(MODEL_FOR_CAUSAL_LM_MAPPING.keys())
  MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)


  @dataclass
  class ModelArguments:
      """
      Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
      """

      model_name_or_path: Optional[str] = field(
          default=None,
          metadata={
              "help": (
                  "The model checkpoint for weights initialization.Don't set if you want to train a model from scratch."
              )
          },
      )
      model_type: Optional[str] = field(
          default=None,
          metadata={"help": "If training from scratch, pass a model type from the list: " + ", ".join(MODEL_TYPES)},
      )
      config_overrides: Optional[str] = field(
          default=None,
          metadata={
              "help": (
                  "Override some existing default config settings when a model is trained from scratch. Example: "
                  "n_embd=10,resid_pdrop=0.2,scale_attn_weights=false,summary_type=cls_index"
              )
          },
      )
      config_name: Optional[str] = field(
          default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
      )
      tokenizer_name: Optional[str] = field(
          default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
      )
      cache_dir: Optional[str] = field(
          default=None,
          metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
      )
      use_fast_tokenizer: bool = field(
          default=True,
          metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
      )
      model_revision: str = field(
          default="main",
          metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
      )
      use_auth_token: bool = field(
          default=False,
          metadata={
              "help": (
                  "Will use the token generated when running `huggingface-cli login` (necessary to use this script "
                  "with private models)."
              )
          },
      )
      torch_dtype: Optional[str] = field(
          default=None,
          metadata={
              "help": (
                  "Override the default `torch.dtype` and load the model under this dtype. If `auto` is passed, the "
                  "dtype will be automatically derived from the model's weights."
              ),
              "choices": ["auto", "bfloat16", "float16", "float32"],
          },
      )

      def __post_init__(self):
          if self.config_overrides is not None and (self.config_name is not None or self.model_name_or_path is not None):
              raise ValueError(
                  "--config_overrides can't be used in combination with --config_name or --model_name_or_path"
              )


  @dataclass
  class DataTrainingArguments:
      """
      Arguments pertaining to what data we are going to input our model for training and eval.
      """

      dataset_name: Optional[str] = field(
          default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
      )
      dataset_config_name: Optional[str] = field(
          default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
      )
      train_file: Optional[str] = field(default=None, metadata={"help": "The input training data file (a text file)."})
      validation_file: Optional[str] = field(
          default=None,
          metadata={"help": "An optional input evaluation data file to evaluate the perplexity on (a text file)."},
      )
      max_train_samples: Optional[int] = field(
          default=None,
          metadata={
              "help": (
                  "For debugging purposes or quicker training, truncate the number of training examples to this "
                  "value if set."
              )
          },
      )
      max_eval_samples: Optional[int] = field(
          default=None,
          metadata={
              "help": (
                  "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                  "value if set."
              )
          },
      )
      streaming: bool = field(default=False, metadata={"help": "Enable streaming mode"})
      block_size: Optional[int] = field(
          default=None,
          metadata={
              "help": (
                  "Optional input sequence length after tokenization. "
                  "The training dataset will be truncated in block of this size for training. "
                  "Default to the model max input length for single sentence inputs (take into account special tokens)."
              )
          },
      )
      overwrite_cache: bool = field(
          default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
      )
      validation_split_percentage: Optional[int] = field(
          default=5,
          metadata={
              "help": "The percentage of the train set used as validation set in case there's no validation split"
          },
      )
      preprocessing_num_workers: Optional[int] = field(
          default=None,
          metadata={"help": "The number of processes to use for the preprocessing."},
      )
      keep_linebreaks: bool = field(
          default=True, metadata={"help": "Whether to keep line breaks when using TXT files or not."}
      )

      def __post_init__(self):
          if self.streaming:
              require_version("datasets>=2.0.0", "The streaming feature requires `datasets>=2.0.0`")

          if self.dataset_name is None and self.train_file is None and self.validation_file is None:
              raise ValueError("Need either a dataset name or a training/validation file.")
          else:
              if self.train_file is not None:
                  extension = self.train_file.split(".")[-1]
                  assert extension in ["csv", "json", "txt"], "`train_file` should be a csv, a json or a txt file."
              if self.validation_file is not None:
                  extension = self.validation_file.split(".")[-1]
                  assert extension in ["csv", "json", "txt"], "`validation_file` should be a csv, a json or a txt file."
      # See all possible arguments in src/transformers/training_args.py
      # or by passing the --help flag to this script.
      # We now keep distinct sets of args, for a cleaner separation of concerns.

  parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
  model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(config_path))

  # Sending telemetry. Tracking the example usage helps us better allocate resources to maintain them. The
  # information sent is the one passed as arguments along with your Python/PyTorch versions.
  send_example_telemetry("run_clm", model_args, data_args)

  # Setup logging
  logging.basicConfig(
      format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
      datefmt="%m/%d/%Y %H:%M:%S",
      handlers=[logging.StreamHandler(sys.stdout)],
  )

  if training_args.should_log:
      # The default of training_args.log_level is passive, so we set log level at info here to have that default.
      transformers.utils.logging.set_verbosity_info()

  log_level = training_args.get_process_log_level()
  logger.setLevel(log_level)
  datasets.utils.logging.set_verbosity(log_level)
  transformers.utils.logging.set_verbosity(log_level)
  transformers.utils.logging.enable_default_handler()
  transformers.utils.logging.enable_explicit_format()

  # Log on each process the small summary:
  logger.warning(
      f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
      + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
  )
  logger.info(f"Training/evaluation parameters {training_args}")

  # Detecting last checkpoint.
  last_checkpoint = None
  logger.info(f"not overwrite_output_dir: {not training_args.overwrite_output_dir}")
  logger.info(f"output_dir: {training_args.output_dir}")
  logger.info(f"do_train: {training_args.do_train}")
  logger.info(f"is_dir: {os.path.isdir(training_args.output_dir)}")
  if os.path.isdir(training_args.output_dir) and training_args.do_train and (not training_args.overwrite_output_dir):
      last_checkpoint = get_last_checkpoint(training_args.output_dir)
      logger.info(f"last_checkpoint: {last_checkpoint}")
      if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
          raise ValueError(
              f"Output directory ({training_args.output_dir}) already exists and is not empty. "
              "Use --overwrite_output_dir to overcome."
          )
      elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
          logger.info(
              f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
              "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
          )

  # Set seed before initializing model.
  set_seed(training_args.seed)

  # Get the datasets: you can either provide your own CSV/JSON/TXT training and evaluation files (see below)
  # or just provide the name of one of the public datasets available on the hub at https://huggingface.co/datasets/
  # (the dataset will be downloaded automatically from the datasets Hub).
  #
  # For CSV/JSON files, this script will use the column called 'text' or the first column if no column called
  # 'text' is found. You can easily tweak this behavior (see below).
  #
  # In distributed training, the load_dataset function guarantee that only one local process can concurrently
  # download the dataset.
  if data_args.dataset_name is not None:
      # Downloading and loading a dataset from the hub.
      raw_datasets = load_dataset(
          data_args.dataset_name,
          data_args.dataset_config_name,
          cache_dir=model_args.cache_dir,
          use_auth_token=True if model_args.use_auth_token else None,
          streaming=data_args.streaming,
          trust_remote_code=True
      )
      if "validation" not in raw_datasets.keys():
          raw_datasets["validation"] = load_dataset(
              data_args.dataset_name,
              data_args.dataset_config_name,
              split=f"train[:{data_args.validation_split_percentage}%]",
              cache_dir=model_args.cache_dir,
              use_auth_token=True if model_args.use_auth_token else None,
              streaming=data_args.streaming,
              trust_remote_code=True
          )
          raw_datasets["train"] = load_dataset(
              data_args.dataset_name,
              data_args.dataset_config_name,
              split=f"train[{data_args.validation_split_percentage}%:]",
              cache_dir=model_args.cache_dir,
              use_auth_token=True if model_args.use_auth_token else None,
              streaming=data_args.streaming,
              trust_remote_code=True
          )
  else:
      data_files = {}
      dataset_args = {}
      if data_args.train_file is not None:
          data_files["train"] = data_args.train_file
      if data_args.validation_file is not None:
          data_files["validation"] = data_args.validation_file
      extension = (
          data_args.train_file.split(".")[-1]
          if data_args.train_file is not None
          else data_args.validation_file.split(".")[-1]
      )
      if extension == "txt":
          extension = "text"
          dataset_args["keep_linebreaks"] = data_args.keep_linebreaks
      raw_datasets = load_dataset(
          extension,
          data_files=data_files,
          cache_dir=model_args.cache_dir,
          use_auth_token=True if model_args.use_auth_token else None,
          **dataset_args,
      )
      # If no validation data is there, validation_split_percentage will be used to divide the dataset.
      if "validation" not in raw_datasets.keys():
          raw_datasets["validation"] = load_dataset(
              extension,
              data_files=data_files,
              split=f"train[:{data_args.validation_split_percentage}%]",
              cache_dir=model_args.cache_dir,
              use_auth_token=True if model_args.use_auth_token else None,
              **dataset_args,
          )
          raw_datasets["train"] = load_dataset(
              extension,
              data_files=data_files,
              split=f"train[{data_args.validation_split_percentage}%:]",
              cache_dir=model_args.cache_dir,
              use_auth_token=True if model_args.use_auth_token else None,
              **dataset_args,
          )

  # See more about loading any type of standard or custom dataset (from files, python dict, pandas DataFrame, etc) at
  # https://huggingface.co/docs/datasets/loading_datasets.html.

  # Load pretrained model and tokenizer
  #
  # Distributed training:
  # The .from_pretrained methods guarantee that only one local process can concurrently
  # download model & vocab.

  config_kwargs = {
      "cache_dir": model_args.cache_dir,
      "revision": model_args.model_revision,
      "use_auth_token": True if model_args.use_auth_token else None,
      "use_cache": False,
  }
  if model_args.config_name:
      config = AutoConfig.from_pretrained(model_args.config_name, **config_kwargs)
  elif model_args.model_name_or_path:
      config = AutoConfig.from_pretrained(model_args.model_name_or_path, **config_kwargs)
  else:
      config = CONFIG_MAPPING[model_args.model_type]()
      logger.warning("You are instantiating a new config instance from scratch.")
      if model_args.config_overrides is not None:
          logger.info(f"Overriding config: {model_args.config_overrides}")
          config.update_from_string(model_args.config_overrides)
          logger.info(f"New config: {config}")
  tokenizer_kwargs = {
      "cache_dir": model_args.cache_dir,
      "use_fast": model_args.use_fast_tokenizer,
      "revision": model_args.model_revision,
      "use_auth_token": True if model_args.use_auth_token else None,
  }
  if model_args.tokenizer_name:
      tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name, **tokenizer_kwargs)
  elif model_args.model_name_or_path:
      tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, **tokenizer_kwargs)
  else:
      raise ValueError(
          "You are instantiating a new tokenizer from scratch. This is not supported by this script."
          "You can do it from another script, save it, and load it from here, using --tokenizer_name."
      )

  if model_args.model_name_or_path:
      torch_dtype = (
          model_args.torch_dtype
          if model_args.torch_dtype in ["auto", None]
          else getattr(torch, model_args.torch_dtype)
      )
      model = AutoModelForCausalLM.from_pretrained(
          model_args.model_name_or_path,
          from_tf=bool(".ckpt" in model_args.model_name_or_path),
          config=config,
          cache_dir=model_args.cache_dir,
          revision=model_args.model_revision,
          use_auth_token=True if model_args.use_auth_token else None,
          torch_dtype=torch_dtype,
      )
  else:
      model = AutoModelForCausalLM.from_config(config)
      n_params = sum({p.data_ptr(): p.numel() for p in model.parameters()}.values())
      logger.info(f"Training new model from scratch - Total size={n_params/2**20:.2f}M params")

  # We resize the embeddings only when necessary to avoid index errors. If you are creating a model from scratch
  # on a small vocab and want a smaller embedding size, remove this test.
  embedding_size = model.get_input_embeddings().weight.shape[0]
  if len(tokenizer) > embedding_size:
      model.resize_token_embeddings(len(tokenizer))

  # Preprocessing the datasets.
  # First we tokenize all the texts.
  if training_args.do_train:
      column_names = list(raw_datasets["train"].features)
  else:
      column_names = list(raw_datasets["validation"].features)
  text_column_name = "text" if "text" in column_names else column_names[0]

  # since this will be pickled to avoid _LazyModule error in Hasher force logger loading before tokenize_function
  tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")

  def tokenize_function(examples):
      with CaptureLogger(tok_logger) as cl:
          output = tokenizer(examples[text_column_name])
      # clm input could be much much longer than block_size
      if "Token indices sequence length is longer than the" in cl.out:
          tok_logger.warning(
              "^^^^^^^^^^^^^^^^ Please ignore the warning above - this long input will be chunked into smaller bits"
              " before being passed to the model."
          )
      return output

  with training_args.main_process_first(desc="dataset map tokenization"):
      if not data_args.streaming:
          print("tokenizing dataset")
          print("num_proc", data_args.preprocessing_num_workers)
          data_args.preprocessing_num_workers = 48
          print("overwrite_cache", data_args.overwrite_cache)
          tokenized_datasets = raw_datasets.map(
              tokenize_function,
              batched=True,
              num_proc=data_args.preprocessing_num_workers,
              remove_columns=column_names,
              load_from_cache_file=not data_args.overwrite_cache,
              desc="Running tokenizer on dataset",
          )
      else:
          tokenized_datasets = raw_datasets.map(
              tokenize_function,
              batched=True,
              remove_columns=column_names,
          )

  if data_args.block_size is None:
      block_size = tokenizer.model_max_length
      if block_size > 1024:
          logger.warning(
              "The chosen tokenizer supports a `model_max_length` that is longer than the default `block_size` value"
              " of 1024. If you would like to use a longer `block_size` up to `tokenizer.model_max_length` you can"
              " override this default with `--block_size xxx`."
          )
          block_size = 1024
  else:
      if data_args.block_size > tokenizer.model_max_length:
          logger.warning(
              f"The block_size passed ({data_args.block_size}) is larger than the maximum length for the model"
              f"({tokenizer.model_max_length}). Using block_size={tokenizer.model_max_length}."
          )
      block_size = min(data_args.block_size, tokenizer.model_max_length)

  # Main data processing function that will concatenate all texts from our dataset and generate chunks of block_size.
  def group_texts(examples):
      # Concatenate all texts.
      concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
      total_length = len(concatenated_examples[list(examples.keys())[0]])
      
      # We drop the small remainder
      if total_length >= block_size:
          total_length = (total_length // block_size) * block_size
      
      # Split by chunks of max_len
      result = {
          k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
          for k, t in concatenated_examples.items()
      }
      result["labels"] = result["input_ids"].copy()
      
      return result
  # Note that with `batched=True`, this map processes 1,000 texts together, so group_texts throws away a remainder
  # for each of those groups of 1,000 texts. You can adjust that batch_size here but a higher value might be slower
  # to preprocess.
  #
  # To speed up this part, we use multiprocessing. See the documentation of the map method for more information:
  # https://huggingface.co/docs/datasets/package_reference/main_classes.html#datasets.Dataset.map

  with training_args.main_process_first(desc="grouping texts together"):
      if not data_args.streaming:
          lm_datasets = tokenized_datasets.map(
              group_texts,
              batched=True,
              num_proc=data_args.preprocessing_num_workers,
              load_from_cache_file=not data_args.overwrite_cache,
              desc=f"Grouping texts in chunks of {block_size}",
          )
      else:
          lm_datasets = tokenized_datasets.map(
              group_texts,
              batched=True,
          )

  if training_args.do_train:
      if "train" not in tokenized_datasets:
          raise ValueError("--do_train requires a train dataset")
      train_dataset = lm_datasets["train"]
      if data_args.max_train_samples is not None:
          max_train_samples = min(len(train_dataset), data_args.max_train_samples)
          train_dataset = train_dataset.select(range(max_train_samples))

  if training_args.do_eval:
      if "validation" not in tokenized_datasets:
          raise ValueError("--do_eval requires a validation dataset")
      eval_dataset = lm_datasets["validation"]
      if data_args.max_eval_samples is not None:
          max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
          eval_dataset = eval_dataset.select(range(max_eval_samples))

      def preprocess_logits_for_metrics(logits, labels):
          if isinstance(logits, tuple):
              # Depending on the model and config, logits may contain extra tensors,
              # like past_key_values, but logits always come first
              logits = logits[0]
          return logits.argmax(dim=-1)

      metric_accuracy = evaluate.load("accuracy")
#       metric_perplexity = evaluate.load("perplexity", module_type="metric")
      

      def compute_metrics(eval_preds):
          preds, labels = eval_preds
          # Move tensors to GPU if they're not already there
          if not isinstance(labels, torch.Tensor):
              labels = torch.tensor(labels)
          if not isinstance(preds, torch.Tensor):
              preds = torch.tensor(preds)
          
          device = torch.cuda.current_device()
          labels = labels.to(device)
          preds = preds.to(device)
          
          labels = labels[..., 1:]  
          preds = preds[..., :-1]  
          
          
          labels = labels.reshape(-1)
          preds = preds.reshape(-1)
          
          
          mask = labels != -100  
          labels = labels[mask]
          preds = preds[mask]
          
          try:
              batch_size = 1000
              total_correct = torch.tensor(0, device=device)
              total_count = torch.tensor(0, device=device)
              
              for i in range(0, labels.size(0), batch_size):
                  batch_labels = labels[i:i+batch_size]
                  batch_preds = preds[i:i+batch_size]
                  
                  mask = batch_labels != -100
                  batch_labels = batch_labels[mask]
                  batch_preds = batch_preds[mask]
                  
                  total_correct += (batch_preds == batch_labels).sum()
                  total_count += batch_labels.numel()
                  
                  del batch_labels, batch_preds

              if dist.is_initialized():
                  dist.all_reduce(total_correct, op=dist.ReduceOp.SUM)
                  dist.all_reduce(total_count, op=dist.ReduceOp.SUM)
                  dist.barrier()  
              
              accuracy = (total_correct / total_count).item() if total_count > 0 else 0
              return {"eval_accuracy": accuracy}
          finally:
              
              torch.cuda.empty_cache()


#   print(model)
#   compressed_layers
  # adding compression
  # Initialize our Trainer
  print(model)
  config = load_config()
  training_config = config.get('training', {})

  if training_config.get('lazy_sampling', False):
      lazy_params = training_config.get('lazy_sampling_params', {})
      if lazy_params.get('schedule') == 'constant':
          p_t = lambda x: lazy_params.get('p_t', 0.5)
          
          if "train" in lm_datasets:
              train_dataset = LazyWikitext(
                  lm_datasets["train"],
                  p_t=p_t,
                  batch_size=training_config.get('batch_size', 8),
                  with_idx=True
              )
  elif training_config.get('aq_sgd', False):
      if "train" in lm_datasets:
          train_dataset = AQSGD_Wikitext(
              lm_datasets["train"],
              batch_size=training_config.get('batch_size',8),
              with_idx=True
          )
  elif training_config.get('large_batch', False):
      large_batch_params = training_config.get('large_batch_params', {})
      param_k = large_batch_params.get('k', 1)
      if "train" in lm_datasets:
          train_dataset = LargeBatchWikitext(
              lm_datasets["train"],
              batch_size=training_config.get('batch_size',8),
              k = param_k,
              with_idx=True
          )

  # Custom training class to maintain metrics
  trainer = CustomTrainer(
      model=model,
      args=training_args,
      train_dataset=train_dataset if training_args.do_train else None,
      eval_dataset=eval_dataset if training_args.do_eval else None,
      tokenizer=tokenizer,
      data_collator=default_data_collator,
      compute_metrics=compute_metrics if training_args.do_eval and not is_torch_tpu_available() else None,
      preprocess_logits_for_metrics=preprocess_logits_for_metrics
      if training_args.do_eval and not is_torch_tpu_available()
      else None,
  )
#   Training
  if training_args.do_train:
      checkpoint = None
      if training_args.resume_from_checkpoint is not None:
          checkpoint = training_args.resume_from_checkpoint
      elif last_checkpoint is not None:
          checkpoint = last_checkpoint
      train_result = trainer.train(resume_from_checkpoint=checkpoint)
      trainer.save_model()  # Saves the tokenizer too for easy upload

      metrics = train_result.metrics

      max_train_samples = (
          data_args.max_train_samples if data_args.max_train_samples is not None else len(train_dataset)
      )
      metrics["train_samples"] = min(max_train_samples, len(train_dataset))

  # Evaluation
  if training_args.do_eval:
      logger.info("*** Evaluate ***")
      
      
      metrics = trainer.evaluate()
      
      try:
          perplexity = math.exp(metrics["eval_loss"])
      except OverflowError:
          perplexity = float("inf")
      
      metrics["perplexity"] = perplexity
      
      trainer.log_metrics("eval", metrics)
      trainer.save_metrics("eval", metrics)
      
      
      torch.cuda.empty_cache()

  kwargs = {"finetuned_from": model_args.model_name_or_path, "tasks": "text-generation"}
  if data_args.dataset_name is not None:
      kwargs["dataset_tags"] = data_args.dataset_name
      if data_args.dataset_config_name is not None:
          kwargs["dataset_args"] = data_args.dataset_config_name
          kwargs["dataset"] = f"{data_args.dataset_name} {data_args.dataset_config_name}"
      else:
          kwargs["dataset"] = data_args.dataset_name

  if training_args.push_to_hub:
      trainer.push_to_hub(**kwargs)
  else:
      trainer.create_model_card(**kwargs)

if __name__ == "__main__":
    main()
