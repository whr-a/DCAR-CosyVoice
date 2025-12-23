# Inference directory
work_dir=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/exp/cosyvoice_6mtp_use5/test-clean
# Reference transcript
gt_text_path=/hpc_stor03/sjtu_home/bohan.li/projects/from_hkw/vall-e/egs/libritts/infer/unicats_b/gt_text.txt
# Generated audio directory
mode=sft
wav_dir=$work_dir/$mode
# NeMo ASR evaluation script
nemo_cmd=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/compute.sh
# SECS computation script
secs_cmd=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/SECS.sh

# Select a visible GPU before running the script
export CUDA_VISIBLE_DEVICES=3

> $work_dir/gen_wav_$mode.scp

# Iterate over all .wav files in the target directory
find "$wav_dir" -type f -name "*.wav" | while read -r file; do
    # Get filename without extension (e.g., "abc_0")
    raw_name=$(basename "$file" .wav)
    
    # Strip trailing "_0" to get the final ID (e.g., "abc")
    file_id="${raw_name%_0}"  # remove trailing "_0"
    
    # Write to gen_wav.scp
    echo "$file_id $file" >> "$work_dir/gen_wav_$mode.scp"
done

# Compute WER
bash $nemo_cmd $work_dir/gen_wav_$mode.scp $work_dir/nemo_$mode.log $gt_text_path
# Compute SECS
bash $secs_cmd $work_dir/gen_wav_$mode.scp $work_dir/secs_$mode.log


gt_text_path=/hpc_stor03/sjtu_home/bohan.li/projects/from_hkw/vall-e/egs/libritts/infer/unicats_b/gt_text.txt
# Generated audio directory
mode=zero_shot
wav_dir=$work_dir/$mode
# NeMo ASR evaluation script
nemo_cmd=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/compute.sh
# SECS computation script
secs_cmd=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/SECS.sh

# Select a visible GPU before running the script
export CUDA_VISIBLE_DEVICES=3

> $work_dir/gen_wav_$mode.scp

# Iterate over all .wav files in the target directory
find "$wav_dir" -type f -name "*.wav" | while read -r file; do
    # Get filename without extension (e.g., "abc_0")
    raw_name=$(basename "$file" .wav)
    
    # Strip trailing "_0" to get the final ID (e.g., "abc")
    file_id="${raw_name%_0}"  # remove trailing "_0"
    
    # Write to gen_wav.scp
    echo "$file_id $file" >> "$work_dir/gen_wav_$mode.scp"
done

# Compute WER
bash $nemo_cmd $work_dir/gen_wav_$mode.scp $work_dir/nemo_$mode.log $gt_text_path
# Compute SECS
bash $secs_cmd $work_dir/gen_wav_$mode.scp $work_dir/secs_$mode.log