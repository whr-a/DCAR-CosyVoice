# 推理目录
prefix="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/exp"
# my= "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/secs/cosyvoice_GRPO"
test_dir="cosyvoice_0mtp_ep20_seed1/test-clean"
work_dir=$prefix/$test_dir
# 转录文本
gt_text_path=/hpc_stor03/sjtu_home/bohan.li/projects/from_hkw/vall-e/egs/libritts/infer/unicats_b/gt_text.txt
# 生成语音目录
wav_dir=$work_dir/zero_shot
# # nemo asr评测脚本
# nemo_cmd=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/compute.sh
# secs 计算脚本
secs_cmd=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/SECS.sh

# 使用脚本时直接选用可视显卡
export CUDA_VISIBLE_DEVICES=1

> $work_dir/gen_wav_$mode.scp

# 遍历目标目录下的所有 .wav 文件
find "$wav_dir" -type f -name "*.wav" | while read -r file; do
    # 获取不带扩展名的文件名（原始名称，如 "abc_0"）
    raw_name=$(basename "$file" .wav)
    
    # 去除末尾的 "_0"（如果存在），得到最终的 ID（如 "abc"）
    file_id="${raw_name%_0}"  # 删除末尾匹配 "_0" 的最短后缀
    
    # 写入到 gen_wav.scp 文件
    echo "$file_id $file" >> "$work_dir/gen_wav.scp"
done

bash $secs_cmd $work_dir/gen_wav.scp $work_dir/secs.log

# gt_text_path=/hpc_stor03/sjtu_home/bohan.li/projects/from_hkw/vall-e/egs/libritts/infer/unicats_b/gt_text.txt
# # 生成语音目录
# mode=zero_shot
# wav_dir=$work_dir/$mode
# # nemo asr评测脚本
# nemo_cmd=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/compute.sh
# # secs 计算脚本
# secs_cmd=/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/SECS.sh

# # 使用脚本时直接选用可视显卡
# export CUDA_VISIBLE_DEVICES=0

# > $work_dir/gen_wav_$mode.scp

# # 遍历目标目录下的所有 .wav 文件
# find "$wav_dir" -type f -name "*.wav" | while read -r file; do
#     # 获取不带扩展名的文件名（原始名称，如 "abc_0"）
#     raw_name=$(basename "$file" .wav)
    
#     # 去除末尾的 "_0"（如果存在），得到最终的 ID（如 "abc"）
#     file_id="${raw_name%_0}"  # 删除末尾匹配 "_0" 的最短后缀
    
#     # 写入到 gen_wav.scp 文件
#     echo "$file_id $file" >> "$work_dir/gen_wav_$mode.scp"
# done

# # 计算wer
# # bash $nemo_cmd $work_dir/gen_wav_$mode.scp $work_dir/nemo_$mode.log $gt_text_path
# # 计算secs
# bash $secs_cmd $work_dir/gen_wav_$mode.scp $work_dir/secs_$mode.log