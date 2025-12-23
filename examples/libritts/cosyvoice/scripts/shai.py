#!/usr/bin/env python3
"""
Filter WAV entries longer than a threshold from wav.scp and write to long_wav.scp.
Assumes wav.scp has lines of the form:
    <utt_id> <wav_path>
"""
import wave
import contextlib

# 输入文件与输出文件（硬编码）
INPUT_SCP = '/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/data/test-clean/wav.scp'
OUTPUT_SCP = '/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/data/test-clean/long_wav.scp'
# 阈值（秒）
THRESHOLD_SECONDS = 10.0


def is_long_wav(path, threshold=THRESHOLD_SECONDS):
    try:
        with contextlib.closing(wave.open(path, 'rb')) as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            duration = frames / float(rate)
            return duration > threshold
    except wave.Error as e:
        print(f"Warning: 无法处理文件 {path}: {e}")
        return False
    except FileNotFoundError:
        print(f"Warning: 文件不存在 {path}")
        return False


def main():
    with open(INPUT_SCP, 'r') as fin, open(OUTPUT_SCP, 'w') as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                print(f"Warning: 行格式错误，跳过: '{line}'")
                continue
            utt_id, wav_path = parts[0], parts[1]
            if is_long_wav(wav_path):
                fout.write(f"{utt_id} {wav_path}\n")


if __name__ == '__main__':
    main()
