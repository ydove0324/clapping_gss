#!/bin/bash

# 设置环境变量
export HF_HOME="~/autodl-tmp/data/huggingface"
export NCCL_P2P_DISABLE='1'
export NCCL_IB_DISABLE='1'
# 设置 CUDA 可见设备
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# 使用 torchrun 启动分布式训练
torchrun \
    --nproc_per_node=8 \
    --master_port=29502 \
    gpt2_distributed_train_from_scratch.py