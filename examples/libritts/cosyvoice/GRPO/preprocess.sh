#!/bin/bash
. ./path.sh || exit 1;

stage=1
stop_stage=3
data_dir=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/train_grpo_data
pretrained_model_dir=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/pretrained_models/CosyVoice-300M
if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
  echo "Data preparation, prepare wav.scp/utt2spk/spk2utt"
  mkdir -p data
  python local/prepare_data.py --src_dir $data_dir --des_dir data/
fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
  tools/extract_embedding.py --dir data/ \
    --onnx_path $pretrained_model_dir/campplus.onnx
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
  tools/extract_speech_token.py --dir data/ \
    --onnx_path $pretrained_model_dir/speech_tokenizer_v1.onnx
fi

if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then

    mkdir -p data/parquet
    tools/make_parquet_list.py --num_utts_per_parquet 1000 \
      --num_processes 10 \
      --src_dir data/ \
      --des_dir data/parquet
fi