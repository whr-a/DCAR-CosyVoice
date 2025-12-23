#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import logging

def main():
    # 硬编码：输入的 wav.scp 文件路径
    wav_scp = '/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/data/test-clean/wav.scp'
    # 硬编码：输出的 JSON 文件路径，放在同一目录下
    output_json = os.path.join("/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice", 'trans.json')

    # 配置日志
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    logger = logging.getLogger(__name__)

    trans_dict = {}

    with open(wav_scp, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 按空白分割为 utt 和 wav_path
            try:
                utt, wav_path = line.split(None, 1)
            except ValueError:
                logger.warning(f"无法解析这行（忽略）：{line}")
                continue

            # 推断对应的 *.trans.tsv 路径
            dir_path = os.path.dirname(wav_path)
            parts = utt.split('_')
            if len(parts) < 2:
                logger.warning(f"utt 名称格式不对（忽略）：{utt}")
                continue
            speaker, chapter = parts[0], parts[1]
            tsv_file = os.path.join(dir_path, f"{speaker}_{chapter}.trans.tsv")

            if not os.path.exists(tsv_file):
                logger.warning(f"TSV 文件不存在：{tsv_file}")
                continue

            # 在 TSV 中查找匹配的行
            content = None
            with open(tsv_file, 'r', encoding='utf-8') as tf:
                for tline in tf:
                    tline = tline.strip()
                    if not tline:
                        continue
                    cols = tline.split('\t')
                    # 至少有三列，且第一列等于 utt
                    if len(cols) >= 3 and cols[0] == utt:
                        content = cols[2]
                        break

            if content is None:
                logger.warning(f"{utt} 在 {tsv_file} 中未找到匹配项")
                continue

            # 存入字典（值用列表包裹，便于后续扩展）
            trans_dict[utt] = [content]

    # 将结果写为 JSON（UTF-8，无 ASCII 转义，美观缩进）
    with open(output_json, 'w', encoding='utf-8') as out_f:
        json.dump(trans_dict, out_f, ensure_ascii=False, indent=2)

    logger.info(f"已生成 {output_json}，共 {len(trans_dict)} 条记录。")

if __name__ == '__main__':
    main()
