#!/bin/bash

# 设置环境变量
# export HF_HOME="~/autodl-tmp/data/huggingface"

# 设置 CUDA 可见设备
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 使用 torchrun 启动分布式训练
torchrun \
    --nproc_per_node=4 \
    --master_port=29501 \
    llama_fsdp.py \
    --config_path="llama2_config/1.yaml"

#torchrun \
    #--nproc_per_node=4 \
    #--master_port=29502 \
    #llama_fsdp.py \
    #--config_path="llama2_config/2.yaml"