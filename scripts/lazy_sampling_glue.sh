#!/bin/bash
export HF_HOME='/data/datasets'
export CUDA_VISIBLE_DEVICES=0
datasets_list=("ax")
#datasets_list=("cola")
for ds in "${datasets_list[@]}"
do 
torchrun --nproc_per_node 1 --master_port 29502 glue.py \
    --datasets "$ds" \
    --log_dir "./logs" \
    --use_compression \
    --compression_layer 12 \
    --compression_ratio 0.3 \
    --config_path glue_finetune_config.yaml
done
