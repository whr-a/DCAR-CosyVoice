import os
import shutil
import argparse
from tqdm import tqdm

def process_wav_scp(wav_scp_path, source_dir, target_dir, overwrite=False):
    """
    处理wav.scp文件，将指定的WAV文件复制到目标目录
    
    参数:
        wav_scp_path (str): wav.scp文件路径
        source_dir (str): WAV文件源目录
        target_dir (str): 目标目录
        overwrite (bool): 是否覆盖已存在的文件
    """
    # 确保目标目录存在
    os.makedirs(target_dir, exist_ok=True)
    
    # 读取wav.scp文件
    with open(wav_scp_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    total_files = len(lines)
    success_count = 0
    fail_count = 0
    skip_count = 0
    
    print(f"开始处理 {total_files} 条记录...")
    
    # 定义可能的子目录列表
    possible_subdirs = ["train-clean-100", "train-clean-360", "train-other-500"]
    
    for line in tqdm(lines, desc="复制进度"):
        line = line.strip()
        if not line:
            continue
            
        # 分割ID和路径
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            print(f"警告: 格式错误的行 '{line}'")
            fail_count += 1
            continue
            
        audio_id, _ = parts
        
        # 解析ID获取子目录信息
        # 例如: 1006_135212_000001_000004 -> 子目录1=1006, 子目录2=135212
        id_parts = audio_id.split('_')
        if len(id_parts) < 2:
            print(f"警告: 无法解析ID '{audio_id}'")
            fail_count += 1
            continue
            
        subdir1, subdir2 = id_parts[0], id_parts[1]
        
        # 尝试在各个子目录中查找文件
        found = False
        for subdir in possible_subdirs:
            source_file = os.path.join(source_dir, subdir, subdir1, subdir2, f"{audio_id}.wav")
            
            if os.path.exists(source_file):
                # 目标文件路径
                target_file = os.path.join(target_dir, f"{audio_id}.wav")
                
                # 检查是否需要跳过已存在的文件
                if os.path.exists(target_file) and not overwrite:
                    skip_count += 1
                    found = True
                    break
                    
                try:
                    # 复制文件
                    shutil.copy2(source_file, target_file)
                    success_count += 1
                    found = True
                    break
                except Exception as e:
                    print(f"错误: 复制文件 '{source_file}' 时出错: {e}")
                    fail_count += 1
                    found = True
                    break
        
        # 如果没有找到文件
        if not found:
            print(f"警告: 文件 '{audio_id}.wav' 未在任何子目录中找到")
            fail_count += 1
    
    # 输出统计信息
    print("\n处理完成!")
    print(f"成功: {success_count}/{total_files}")
    print(f"跳过: {skip_count}/{total_files}")
    print(f"失败: {fail_count}/{total_files}")

if __name__ == "__main__":
    
    process_wav_scp(
        wav_scp_path="/hpc_stor03/sjtu_home/bohan.li/projects/from_hkw/vall-e/egs/libritts/metadata/s3tokenizer_50hz/tiny_grpo_train/feats.scp",
        source_dir="/hpc_stor03/sjtu_home/haoran.wang/dataset/libritts",
        target_dir="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/cosyvoice/cli/GRPO/train_grpo_data"
    )