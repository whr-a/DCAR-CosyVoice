import os
import logging
import shutil
import json

# 配置日志
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# 读取 infer.scp 文件获取所有 ID
def get_ids_from_scp(scp_file_path):
    ids = []
    with open(scp_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            id_part = line.split(' ')[0].strip()
            ids.append(id_part)
    return ids

# 根据 ID 生成 wav 文件路径
def generate_wav_path(id):
    base_dirs = [
        "/hpc_stor03/sjtu_home/haoran.wang/dataset/libritts/test-clean"
    ]
    parts = id.split('_')
    relative_path = os.path.join(parts[0], parts[1], f"{id}.wav")
    for base_dir in base_dirs:
        full_path = os.path.join(base_dir, relative_path)
        if os.path.exists(full_path):
            return full_path
    return None

# 获取转录文本
def get_transcription(wav):
    if wav is None:
        return None
    base_name = os.path.basename(wav)
    parts = base_name.split('_')
    tsv_file_name = '_'.join(parts[:2]) + '.book.tsv'
    tsv_file_path = os.path.join(os.path.dirname(wav), tsv_file_name)
    utt = os.path.basename(wav).replace('.wav', '')
    spk = utt.split('_')[0]
    if not os.path.exists(tsv_file_path):
        logger.warning('{} do not exsist'.format(tsv_file_path))
        return None
    content = None
    with open(tsv_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line_parts = line.strip().split('\t')
            if len(line_parts) >= 3 and line_parts[0] == utt:
                content = line_parts[2]
                break
    if content is None:
        logger.warning('No matching entry found for {} in {}'.format(utt, tsv_file_path))
    return content

# 主函数
def main(scp_file_path, output_wav_dir, output_json_path):
    # 创建输出 wav 目录
    os.makedirs(output_wav_dir, exist_ok=True)
    ids = get_ids_from_scp(scp_file_path)
    transcription_dict = {}
    for id in ids:
        wav_path = generate_wav_path(id)
        if wav_path:
            # 复制 wav 文件到指定目录
            shutil.copy2(wav_path, os.path.join(output_wav_dir, os.path.basename(wav_path)))
            # 获取转录文本
            transcription = get_transcription(wav_path)
            if transcription is not None:
                transcription_dict[id] = [transcription]
    # 保存转录文本到 json 文件
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(transcription_dict, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    scp_file_path = '/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/data/test-clean/long_wav.scp'
    output_wav_dir = '/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/long_wavs'
    output_json_path = '/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/long_wav_trans.json'
    main(scp_file_path, output_wav_dir, output_json_path)
