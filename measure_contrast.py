"""Epistemic contrast diagnostic before distillation (Section 3 / Eq. 2).

Measures the reflection-marker density rho(c_+) and rho(c_-) (markers per 1,000
generated tokens, Table 4 lexicon) and their epistemic contrast Delta_rho = rho(c_+) - rho(c_-)
on a frozen base model before any gradient updates.
"""

import argparse
import json
from pathlib import Path

from epic.contexts import SETTINGS, get_setting, render_context_prompt
from epic.metrics import count_reflections


def parse_args():
    ap = argparse.ArgumentParser(description="Measure epistemic contrast Delta_rho before distillation.")
    ap.add_argument("--model", type=str, required=True, help="HF model ID or local path")
    ap.add_argument("--setting", type=str, choices=sorted(SETTINGS), required=True)
    ap.add_argument("--dataset", type=str, default="siyanzhao/Openthoughts_math_30k_opsd")
    ap.add_argument("--dataset_split", type=str, default="train")
    ap.add_argument("--problem_key", type=str, default="problem")
    ap.add_argument("--num_problems", type=int, default=100)
    ap.add_argument("--n_samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=str, default="")
    return ap.parse_args()


def main():
    args = parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = get_setting(args.setting)
    ds = load_dataset(args.dataset, split=args.dataset_split).shuffle(seed=args.seed)
    problems = [ds[i][args.problem_key] for i in range(min(args.num_problems, len(ds)))]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )
    sp = SamplingParams(
        n=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=-1,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    def measure_side(ctx):
        prompts = [render_context_prompt(tokenizer, p, ctx) for p in problems]
        outputs = llm.generate(prompts, sp)
        densities, lengths = [], []
        for out in outputs:
            for o in out.outputs:
                n_tok = len(o.token_ids)
                densities.append(count_reflections(o.text, n_tok)["per_1k"])
                lengths.append(n_tok)
        return {
            "rho_per_1k": sum(densities) / len(densities),
            "mean_tokens": sum(lengths) / len(lengths),
            "n_rollouts": len(densities),
        }

    pos_stats = measure_side(spec.pos)
    neg_stats = measure_side(spec.neg)
    delta_rho = pos_stats["rho_per_1k"] - neg_stats["rho_per_1k"]

    report = {
        "model": args.model,
        "setting": args.setting,
        "pos": pos_stats,
        "neg": neg_stats,
        "delta_rho": delta_rho,
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
