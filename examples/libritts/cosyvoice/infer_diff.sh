#!/bin/bash
# Copyright 2024 Alibaba Inc. All Rights Reserved.
. ./path.sh || exit 1;

stage=4
stop_stage=4

pretrained_model_dir=../../../pretrained_models/CosyVoice-300M
seed=1

# inference
if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
  echo "Run inference. Please make sure utt in tts_text is in prompt_data"
  for x in test-clean; do
    for mode in zero_shot; do
      python cosyvoice/bin/inference.py --mode $mode \
        --config conf/infer_diff.yaml \
        --seed $seed \
        --have_kv_cache 0\
        --prompt_data data/$x/parquet/data.list \
        --prompt_utt2data data/$x/parquet/utt2data.list \
        --tts_text `pwd`/trans_long_wav.json \
        --llm_model `pwd`/exp/cosyvoice_Diff/llm/torch_ddp/llm_ep20.pt \
        --flow_model $pretrained_model_dir/flow.pt \
        --hifigan_model $pretrained_model_dir/hift.pt \
        --result_dir `pwd`/exp/cosyvoice_Diff_ep20_seed${seed}_testclean_long_testkvcache/$x/$mode
    done
  done
fi
