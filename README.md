# EpiC: Epistemic Contrastive Self-Distillation

Official implementation of **"What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast"**.

<p align="center">
  <img src="assets/fig1_dynamics.png" width="96%" alt="EpiC training dynamics across four self-distillation settings" />
</p>

## Overview

Why does On-Policy Self-Distillation (OPSD) with privileged context (e.g., reference solutions) sometimes improve reasoning and sometimes cause thinking collapse?

1. **Epistemic Contrast Law**: Across controlled privileged-context interventions, the difference in reflection-marker density between teacher and student before distillation, $\Delta \rho(c, c_0) = \rho(c) - \rho(c_0)$, linearly predicts post-training reasoning accuracy ($R^2 = 0.995 / 0.992 / 0.971$ on Qwen3-1.7B / 4B / 8B). Reference solutions often hurt distillation because hindsight shortcuts suppress teacher reflection.

<p align="center">
  <img src="assets/fig2_reflection_law.png" width="96%" alt="The Epistemic Contrast Law across Qwen3-1.7B, 4B, and 8B" />
</p>

2. **Epistemic Contrastive Self-Distillation (EpiC)**: Instead of relying on reference solutions or verifiers, EpiC contrasts the same frozen base model $\pi_0$ under a deliberative context $c_+$ and a direct context $c_-$, forming a closed-form static target:
   $$\pi_\alpha(v \mid x, y_{<t}) \propto \pi_+(v \mid x, y_{<t}) \exp\!\bigl(\alpha\,\tilde{s}(v \mid x, y_{<t})\bigr)$$
   distilled into the student via exact, unclipped forward KL on on-policy rollouts. EpiC requires no ground-truth solutions, no external reward model, and no extra model calls per decoding step at inference time.

## Installation

```bash
conda create -n epic python=3.11 -y
conda activate epic
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

## Repository Structure

```text
EpiC/
├── README.md
├── LICENSE
├── requirements.txt
├── accelerate.yaml              # DeepSpeed ZeRO-2 config (GPU count passed via --num_processes)
├── assets/
│   ├── fig1_dynamics.png
│   └── fig2_reflection_law.png
├── epic/
│   ├── __init__.py
│   ├── contexts.py              # Four canonical settings (t2nt, nt2nt, t2t, instruct) and prefixes u_+, u_-
│   ├── data_collator.py         # Left-padded solution-free prompt collator
│   ├── loss.py                  # Guarded closed-form target pi_alpha & exact unclipped forward KL
│   ├── trainer.py               # EpiCTrainer (Algorithm 1: frozen dual-context target + vLLM rollouts)
│   └── metrics.py               # Reflection-marker lexicon (Table 4) and density metric
├── train_epic.py                # Unified training entry point
├── measure_contrast.py          # Epistemic contrast diagnostic before distillation (Delta_rho)
├── eval/
│   ├── eval_math.py             # AIME24/25/26, HMMT25, AMC23, MATH-500 (vLLM + math_verify)
│   ├── eval_ood.py              # SciBench, LogiQA 2.0
│   └── eval_lcb_v6.py           # LiveCodeBench v6 (test6)
├── scripts/
│   ├── train.sh                 # Unified training launcher across all four settings
│   └── eval.sh                  # Multi-GPU data-parallel math evaluation launcher
└── tests/
    └── test_epic.py             # Unit tests for context alignment, target math, and loss
```

## Quick Start

All four settings share one default hyperparameter configuration (`alpha=2.0`, `tau=0.01`, `M=3.0`, LoRA `r=64`, `lr=5e-6`, effective batch size `32`, `300` steps) using math prompts only from [`siyanzhao/Openthoughts_math_30k_opsd`](https://huggingface.co/datasets/siyanzhao/Openthoughts_math_30k_opsd).

### 1. Train with EpiC

```bash
# (a) Cross-Mode (Thinking -> Non-Thinking)
bash scripts/train.sh t2nt Qwen/Qwen3-4B outputs/qwen3-4b-t2nt 8

# (b) Strict Non-Thinking (Non-Thinking -> Non-Thinking)
bash scripts/train.sh nt2nt Qwen/Qwen3-4B outputs/qwen3-4b-nt2nt 8

# (c) Strict Thinking (Thinking -> Thinking)
bash scripts/train.sh t2t Qwen/Qwen3-4B outputs/qwen3-4b-t2t 8

# (d) Pure Instruction-Tuned (Instruct -> Instruct)
bash scripts/train.sh instruct Qwen/Qwen3-4B-Instruct-2507 outputs/qwen3-4b-inst 8
```

On 4 GPUs, pass `4` as the last argument (`scripts/train.sh` automatically sets `--grad_accum 2` to keep effective batch size 32).

### 2. Evaluate

```bash
# In-domain competition math (AIME24, AIME25, HMMT25, AMC23, AIME26 at avg@12)
bash scripts/eval.sh Qwen/Qwen3-4B nt eval_outputs/qwen3-4b-t2nt outputs/qwen3-4b-t2nt 8

# MATH-500 (avg@4)
bash scripts/eval.sh Qwen/Qwen3-4B nt eval_outputs/qwen3-4b-t2nt-m500 outputs/qwen3-4b-t2nt 8 math500

# Out-of-domain suite (SciBench / LogiQA 2.0 JSONL with fields: benchmark, index, kind, prompt, answer, n)
python -m eval.eval_ood --model Qwen/Qwen3-4B --lora outputs/qwen3-4b-t2nt --mode nt --suite ood_suite.jsonl --output_dir eval_outputs/ood

# LiveCodeBench v6 (test6.jsonl from livecodebench/code_generation_lite, release v6)
python -m eval.eval_lcb_v6 --mode gen --model Qwen/Qwen3-4B --lora outputs/qwen3-4b-t2nt --template_mode nt --data test6.jsonl --output_dir eval_outputs/lcb
python -m eval.eval_lcb_v6 --mode grade --data test6.jsonl --output_dir eval_outputs/lcb --lcb_repo /path/to/LiveCodeBench
```

`scripts/eval.sh` automatically merges `rank*.jsonl` across GPUs and writes `summary.json` into `<output_dir>`.

### 3. Epistemic Contrast Diagnostic

Measure $\rho(c_+)$, $\rho(c_-)$, and $\Delta \rho(c_+, c_-)$ on a frozen model before distillation:

```bash
python measure_contrast.py --model Qwen/Qwen3-4B --setting t2nt --num_problems 100
```

## Main Results

Strict non-thinking mode (`NT -> NT`, matching the published 5-benchmark evaluation protocol):

| Model | Method | GT | AIME24 | AIME25 | HMMT25 | MATH-500 | AMC23 | Avg. | $\Delta$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | Base (`NT`) | --- | 25.8 | 17.8 | 10.8 | 84.1 | 66.3 | 41.0 | --- |
| | GRPO | ✓ | 25.0 | 22.5 | 15.0 | 86.2 | 80.6 | 45.9 | +4.9 |
| | DAPD | ✓ | 30.3 | 22.8 | 13.1 | 87.0 | 76.9 | 46.0 | +5.0 |
| | u-OPSD | ✗ | 37.5 | 27.8 | 14.4 | 86.5 | 81.3 | 49.5 | +8.5 |
| | STONE | ✗ | 43.9 | 33.1 | 21.9 | 88.9 | 83.1 | 54.2 | +13.2 |
| | **EpiC (Ours)** | **✗** | **70.3** | **59.2** | **38.3** | **95.2** | **95.0** | **71.6** | **+30.6** |
| **Qwen3-8B** | Base (`NT`) | --- | 27.5 | 23.3 | 13.6 | 84.1 | 69.4 | 43.6 | --- |
| | GRPO | ✓ | 30.6 | 21.9 | 13.1 | 87.9 | 73.8 | 45.4 | +1.9 |
| | DAPD | ✓ | 30.8 | 26.1 | 9.4 | 85.7 | 73.1 | 45.0 | +1.5 |
| | u-OPSD | ✗ | 45.6 | 34.7 | 18.6 | 89.6 | 83.1 | 54.3 | +10.7 |
| | STONE | ✗ | 65.6 | 50.0 | 32.2 | 93.7 | 90.0 | 66.3 | +22.7 |
| | **EpiC (Ours)** | **✗** | **72.5** | **68.3** | **41.9** | **95.8** | **93.1** | **74.3** | **+30.8** |

Across all 14 configurations spanning six models (Qwen3-1.7B/4B/8B, SmolLM3-3B, Qwen3-4B-Instruct-2507, Olmo-3-7B-Instruct), EpiC improves both in-domain competition math and out-of-domain averages over every base model and standard OPSD, and surpasses every hybrid model's native thinking baseline in cross-mode `T -> NT` distillation without thinking tags.

## Running Unit Tests

```bash
pytest tests/test_epic.py -v
```

## Citation

```bibtex
@article{yang2026epic,
  title={What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast},
  author={Yang, Yongkang and Hao, Zhezheng and Liang, Xiaoyun and Dong, Hande},
  journal={arXiv preprint},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
