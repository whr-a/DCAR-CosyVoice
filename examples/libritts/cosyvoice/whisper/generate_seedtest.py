import os
import re
import whisper
from normalizers.english import EnglishTextNormalizer
import jiwer
import sys
import json
def extract_file_id(file_path):
    filename = os.path.basename(file_path)
    return filename[:-4]

def transcribe_and_save(gen_dir, gen_txt_path):
    if os.path.exists(gen_txt_path) and os.path.getsize(gen_txt_path) > 0:
        print(f"文件 '{gen_txt_path}' 已存在且不为空，跳过处理")
        return  # 直接结束函数
    print(f"Transcribing {gen_dir}...")

    with open(gen_txt_path, 'w') as f:
        for filename in os.listdir(gen_dir):
            if filename.endswith(".wav"):
                file_path = os.path.join(gen_dir, filename)
                result = model.transcribe(file_path)
                file_id = extract_file_id(file_path)

                f.write(f"{file_id} {result['text']}\n")

def calculate_wer(wav_scp, gt_text, output_path):
    normalizer = EnglishTextNormalizer()
    # Step 1: Load the ground truth texts (gt_text)
    utt2text = dict()
    with open(gt_text, 'r') as fr:
        data = json.load(fr)
        for utt_id, text_list in data.items():
            utt2text[utt_id] = text_list[0] 

    # Step 2: Load the predicted texts directly from wav_scp (assumed to be the ASR output)
    pred_texts = dict()
    with open(wav_scp, 'r') as fr:
        for line in fr.readlines():
            terms = line.strip().split()
            pred_texts[terms[0]] = " ".join(terms[1:])

    # Step 3: Normalize the ground truth and predicted texts
    keys = list(utt2text.keys())
    gt_texts = [normalizer(utt2text[utt]) for utt in keys]
    pred_texts_normalized = [normalizer(pred_texts[utt]) for utt in keys]
    l = len(gt_texts)
    i = 0
    while i < l:
        text = gt_texts[i]
        if not text.strip():  # This checks if the text is empty or contains only whitespace
            print(f"Empty ground truth at index {i}: {text}")

            gt_texts.pop(i)  # 删除对应的 ground truth（如果键存在）
            pred_texts_normalized.pop(i)  # 删除对应的预测文本（如果键存在）
            l = l - 1
        else: 
            i = i + 1
    
    # Step 4: Calculate WER for each sample
    wer_list = []
    for i in range(len(pred_texts_normalized)):
        measures = jiwer.compute_measures([gt_texts[i]], [pred_texts_normalized[i]])
        wer_list.append([measures['wer'], measures['substitutions'], measures['deletions'], measures['insertions'], i])

    # Step 5: Sort by WER in descending order
    sorted_wer = sorted(wer_list, key=lambda x: x[0], reverse=True)

    # Check if the output directory exists, if not, create it
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Open the output file for writing results
    with open(output_path, 'w') as f:
        # Step 6: Write detailed results for each sample
        for wer, sub, del_, ins, i in sorted_wer:
            f.write(f"for utt {keys[i]}\n")
            f.write(f"WER = {100 * wer:.2f} %; # SUB = {sub}; # DEL = {del_}; # INS = {ins}\n")
            f.write("============ GT ===============\n" + gt_texts[i] + "\n")
            f.write("============ ASR =============\n" + pred_texts_normalized[i] + "\n")
            f.write("\n")

        # Step 7: Calculate total WER and breakdown
        
        measures = jiwer.compute_measures(gt_texts, pred_texts_normalized)

        wer = measures['wer']
        sub = measures['substitutions']
        del_ = measures['deletions']
        ins = measures['insertions']
        if wer != 0:
            total_len = (sub + del_ + ins) / wer
            
            f.write(f"Total WER: {100 * wer} %; SUB = {100 * sub / total_len} %; DEL = {100 * del_ / total_len} %; INS = {100 * ins / total_len} %\n")
        else:
            f.write(f"Total WER: {100 * wer} %")

if __name__ == '__main__':

    print("loading")
    model_path = "/hpc_stor03/sjtu_home/haoran.wang/Work/noisy/eval/whisper/model/large-v3.pt"  # 本地模型文件路径
    model = whisper.load_model(model_path)
    print("load over")
    seed = "42"

    prefix = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/infer"
    my = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/whisper/cosyvoice_GRPO"
    test_dir = [f"sft_reward12_lr2e-6_epoch4_seed{seed}/wav", f"sft_reward123_lr2e-6_epoch4_seed{seed}/wav", f"zero_shot_reward12_lr2e-6_epoch4_seed{seed}/wav", f"zero_shot_reward123_lr2e-6_epoch4_seed{seed}/wav"]
    for sub in test_dir:
        input_dir = os.path.join(prefix, sub)
        output_dir = os.path.join(my, sub)
        os.makedirs(output_dir, exist_ok = True)
        output_file = os.path.join(output_dir, f"whisper_asr.scp")

        transcribe_and_save(input_dir, output_file)

        gt_json = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/transcriptions.json"
        wer_output = os.path.join(output_dir, f"whisper_wer.txt")
        calculate_wer(output_file, gt_json, wer_output)