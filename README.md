# DCAR-CosyVoice

DCAR-CosyVoice extends CosyVoice's AR (autoregressive) token model with multiple prediction heads and trains a head-selection policy using GRPO, so inference can adaptively decide how many heads to use.

This repo releases code only.

## Core Idea (for reviewers)
- Multi-head AR decoding: add prediction heads on top of the AR LLM to generate multiple next-token hypotheses.
- Head scheduling: a lightweight policy selects how many heads to use per step.
- GRPO training: optimize the scheduling policy with a reward combining ASR-based quality and head-usage regularization.

## Code Map
- Multi-head AR LLM: `cosyvoice/llm/llm.py` (`MultiheadTransformerLM`, `add_heads`, `add_predict_layers`)
- Head scheduling policy: `cosyvoice/llm/head_schedulers.py` (`BiasedPolicy`)
- GRPO training: `cosyvoice/cli/GRPO/run.py`, `cosyvoice/cli/GRPO/loss.py`, `cosyvoice/cli/GRPO/replay_buffer.py`
- GRPO model wrapper: `cosyvoice/cli/GRPO/grpo_model.py`
- Inference entry: `cosyvoice/bin/inference.py` (supports `--use_head`)
- End-to-end TTS model: `cosyvoice/cli/model.py`, `cosyvoice/cli/frontend.py`
- Flow/Vocoder: `cosyvoice/flow/`, `cosyvoice/hifigan/`

## Installation
```bash
pip install -r requirements.txt
```

## Data Preparation (token/embedding)
Utilities:
- `tools/extract_speech_token.py`
- `tools/extract_embedding.py`
- `tools/make_parquet_list.py`

## Training
Example scripts/configs (LibriTTS):
- Configs: `examples/libritts/cosyvoice/conf/`
- LLM/Flow training: `examples/libritts/cosyvoice/train_*.sh`
- Inference scripts: `examples/libritts/cosyvoice/infer*.sh`

## GRPO Training (Head Scheduling)
- Config: `examples/libritts/cosyvoice/conf/grpo_6head.yaml`
- Script: `cosyvoice/cli/GRPO/run.py`
- Example folder: `examples/libritts/cosyvoice/GRPO/`

## Inference
CLI inference (supports multi-head control):
```bash
python -m cosyvoice.bin.inference \
  --llm_model <path> --flow_model <path> --hifigan_model <path> \
  --use_head <k>
```

Programmatic:
```python
from cosyvoice.cli.cosyvoice import CosyVoice
cosyvoice = CosyVoice("pretrained_models/CosyVoice-300M")
for out in cosyvoice.inference_zero_shot(text, prompt_text, prompt_wav, stream=False):
    ...
```
