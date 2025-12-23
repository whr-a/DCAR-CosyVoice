#!/usr/bin/env bash
set -euo pipefail

# —— 固定不变的路径 —— #
PROMPT_DATA="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/data/test-clean/parquet/data.list"
TTS_TEXT="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/transcriptions.json"
UTT2DATA="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/data/test-clean/parquet/utt2data.list"
PRETRAINED_DIR="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/pretrained_models/CosyVoice-300M"
CONFIG="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/conf/grpo_6head.yaml"
SAVE_DIR_BASE="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/infer"

# —— 可调整的默认值 —— #
EPOCH="4"
SEED="1"
TTS_TYPE="cosyvoice.mtp6"

# —— 要循环的配置 —— #
# MODES=(sft zero_shot)
# REWARDS=(12 123)

MODES=(zero_shot)
REWARDS=(123)

for MODE in "${MODES[@]}"; do
  for REWARD in "${REWARDS[@]}"; do

    # 构造输出目录名
    SAVE_SUB="${MODE}_reward${REWARD}_lr2e-6_epoch${EPOCH}_seed${SEED}_testtime"
    SAVE_DIR="${SAVE_DIR_BASE}/${SAVE_SUB}"

    # 确保输出目录存在
    mkdir -p "$SAVE_DIR"

    # policy 模型路径（基于 MODE 和 REWARD）
    POLICY_MODEL="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/ckpt/cosyvoice.mtp6_tiny_grpo_train_${MODE}_reward${REWARD}/epoch-${EPOCH}-batch-25.pt"

    echo "========================================="
    echo "Running MODE=$MODE | REWARD=$REWARD"
    echo "Output -> $SAVE_DIR"
    echo "========================================="

    python3 policy_infer.py \
      --prompt_data      "$PROMPT_DATA" \
      --tts_text         "$TTS_TEXT" \
      --prompt_utt2data  "$UTT2DATA" \
      --mode             "$MODE" \
      --reward           "$REWARD" \
      --epoch            "$EPOCH" \
      --seed             "$SEED" \
      --tts_type         "$TTS_TYPE" \
      --save_dir         "$SAVE_DIR" \
      --pretrained_model "$PRETRAINED_DIR" \
      --policy_model     "$POLICY_MODEL" \
      --config           "$CONFIG" \

  done
done
