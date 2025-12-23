import json
import argparse

def convert_text_to_json(input_file, output_file):
    result = {}
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            # 跳过空行
            if not line.strip():
                continue
            
            # 分割ID和文本（最多分割一次）
            parts = line.strip().split(' ', 1)
            if len(parts) != 2:
                print(f"跳过格式错误的行: {line.strip()}")
                continue
                
            uid, text = parts
            result[uid] = [text]  # 将文本放入数组中

    # 写入JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    inputs = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/data/text"
    outputs = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/data/text.json"
    
    convert_text_to_json(inputs, outputs)
    print(f"转换完成！输出文件已保存至: {outputs}")