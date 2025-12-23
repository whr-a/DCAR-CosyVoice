#!/usr/bin/env python3
import os
import whisper
import jiwer
import json
from normalizers.english import EnglishTextNormalizer

def extract_file_id(file_path):
    filename = os.path.basename(file_path)
    return filename[:-6]

def transcribe_and_save(gen_dir, gen_txt_path):
    if os.path.exists(gen_txt_path) and os.path.getsize(gen_txt_path) > 0:
        print(f"[SKIP] '{gen_txt_path}' already exists and is non-empty")
        return
    print(f"[TRANSCRIBE] {gen_dir}")
    with open(gen_txt_path, 'w') as f:
        for fn in os.listdir(gen_dir):
            if fn.endswith(".wav"):
                path = os.path.join(gen_dir, fn)
                res = model.transcribe(path)
                utt = extract_file_id(path)
                f.write(f"{utt} {res['text']}\n")

def calculate_wer(scp_path, gt_json, out_path):
    normalizer = EnglishTextNormalizer()
    # load GT
    with open(gt_json, 'r') as fr:
        data = json.load(fr)
    utt2gt = {u: txts[0] for u, txts in data.items()}
    # load pred
    pred = {}
    with open(scp_path, 'r') as fr:
        for line in fr:
            u, *rest = line.strip().split()
            pred[u] = " ".join(rest)
    # align lists
    keys = list(utt2gt.keys())
    gt_norm = [normalizer(utt2gt[k]) for k in keys]
    pr_norm = [normalizer(pred.get(k, "")) for k in keys]
    # drop empty GT
    i = 0
    while i < len(gt_norm):
        if not gt_norm[i].strip():
            gt_norm.pop(i)
            pr_norm.pop(i)
        else:
            i += 1
    # per-sample measures
    measures = []
    for idx, (g, p) in enumerate(zip(gt_norm, pr_norm)):
        m = jiwer.compute_measures([g], [p])
        measures.append((m['wer'], m['substitutions'], m['deletions'], m['insertions'], idx))
    measures.sort(key=lambda x: x[0], reverse=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        for wer, sub, dele, ins, idx in measures:
            f.write(f"for utt {keys[idx]}\n")
            f.write(f"WER = {100*wer:.2f} %; SUB={sub}; DEL={dele}; INS={ins}\n")
            f.write("============ GT ===============\n" + gt_norm[idx] + "\n")
            f.write("============ ASR =============\n" + pr_norm[idx] + "\n\n")
        # total
        M = jiwer.compute_measures(gt_norm, pr_norm)
        w, s, d, i_ = M['wer'], M['substitutions'], M['deletions'], M['insertions']
        if w > 0:
            total_len = (s + d + i_) / w
            f.write(f"Total WER: {100*w:.2f}%  SUB={100*s/total_len:.2f}%  DEL={100*d/total_len:.2f}%  INS={100*i_/total_len:.2f}%\n")
        else:
            f.write(f"Total WER: {100*w:.2f}%\n")

if __name__ == '__main__':

    seed = 1

    USE_HEADS = range(0, 1)

    PREFIX   = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/exp"
    # TEST_SUB = "cosyvoice_6mtp_use6/re_test-clean"
    GT_JSON  = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/transcriptions.json"

    print("Loading Whisper model…")
    model = whisper.load_model("/hpc_stor03/sjtu_home/haoran.wang/Work/noisy/eval/whisper/model/large-v3.pt")
    print("Model loaded.")

    # for seed in SEEDS:
    for head in USE_HEADS:
        for mode in ["sft"]:
            base = os.path.join(PREFIX, f"seed{seed}/cosyvoice_6mtp_use{head}_seed{seed}/test-clean")
            wav_dir = os.path.join(base, mode)
            if not os.path.isdir(wav_dir):
                print(f"[WARN] skip missing dir {wav_dir}")
                continue

            scp_out = os.path.join(base, f"whisper_{mode}_asr.scp")
            wer_out = os.path.join(base, f"whisper_{mode}_wer.txt")

            print(f"\n=== seed={seed} | head={head} | mode={mode} ===")
            transcribe_and_save(wav_dir, scp_out)
            calculate_wer(scp_out, GT_JSON, wer_out)
    print("\nAll done.")
