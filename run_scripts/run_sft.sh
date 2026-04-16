#!/bin/bash
#SBATCH --job-name=llama3-sft           # 作业名称
#SBATCH --output=logs/sft_%j.log        # 标准输出日志 %j 会被替换为job ID
#SBATCH --error=logs/sft_%j.err         # 错误日志
#SBATCH --nodes=1                       # 节点数
#SBATCH --ntasks=1                      # 总任务数
#SBATCH --gres=shard:16                    # 请求1张GPU
#SBATCH --cpus-per-task=16              # 每个任务使用的CPU核心数
#SBATCH --mem=128G                       # 总内存
#SBATCH --time=2-00:00:00                 # 最长运行时间 (hh:mm:ss)
#SBATCH --partition=gpu                 # 分区名称（根据你集群设置）
#SBATCH --comment=llama3-sft            # 可选，任务说明


# Optional: 设置WandB环境变量
export WANDB_PROJECT=llama3-sft
export WANDB_MODE=online
export WANDB_DIR=/home/iiserver32/wandb_logs  # 确保这个路径存在

# === 运行训练脚本 ===

# python sft/llama3/main.py \
#   --ckpt_path ~/Workbench/fyb/trecRAG/models/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/e1945c40cd546c78e41f1151f4db032b271faeaa \
#   --data_path rl/datasets/warmup/warm_up_multi_hop_llama3.json \
#   --task llama3_8B_smartrag_warmup

RUN_INFER=1 python sft/llama3/fine_tuning.py