#!/usr/bin/env bash
# Copyright 2024 Alibaba Inc. All Rights Reserved.
. ./path.sh || exit 1;

stage=4
stop_stage=4

pretrained_model_dir=../../../pretrained_models/CosyVoice-300M

# -- Added SEED variable -- #
SEED=42

# inference
if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
  echo "Run inference. Please make sure utt in tts_text is in prompt_data"
  for x in test-clean; do
    for use_head in {1..2}; do
      for mode in zero_shot; do

        # Build output path with head and seed
        RESULT_DIR=`pwd`/exp/diff_mtp/cosyvoice_diff_6mtp_use${use_head}_seed${SEED}/$x/$mode
        mkdir -p "$RESULT_DIR"

        echo "-----------------------------------------"
        echo "dataset=$x | mode=$mode | head=$use_head | seed=$SEED"
        echo "output -> $RESULT_DIR"
        echo "-----------------------------------------"

        python cosyvoice/bin/inference.py \
          --mode           "$mode" \
          --use_head       $use_head \
          --seed           $SEED \
          --have_kv_cache  1\
          --config         conf/infer_diff_mtp.yaml \
          --prompt_data    data/$x/parquet/data.list \
          --prompt_utt2data data/$x/parquet/utt2data.list \
          --tts_text       `pwd`/trans_long_wav.json \
          --llm_model      `pwd`/exp/cosyvoice_Diff_mtp/llm/torch_ddp/llm_ep20.pt \
          --flow_model     "$pretrained_model_dir/flow.pt" \
          --hifigan_model  "$pretrained_model_dir/hift.pt" \
          --result_dir     "$RESULT_DIR"

      done
    done
  done
fi
