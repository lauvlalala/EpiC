"""vLLM evaluation for competition math benchmarks (AIME24/25/26, HMMT25, AMC23, MATH-500).

Matches the evaluation protocol in Table 7:
  - Decoding: T=1.0, top-p=0.95, top-k=-1, max_tokens=38,912, seed=42
  - Competition benchmarks: avg@12 (or avg@4 for AMC23 under the Table 2 protocol)
  - MATH-500: avg@4
  - Grading: math_verify exact symbolic equivalence over the last \\boxed{...} answer
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional


def summarize_results(output_dir: Path) -> dict:
    """Merge rank*.jsonl shards in output_dir, print per-benchmark avg@k, and write summary.json."""
    by_bench: dict[str, dict[int, float]] = {}
    for path in sorted(output_dir.glob("rank*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            n = max(int(rec["n"]), 1)
            by_bench.setdefault(rec["benchmark"], {})[int(rec["index"])] = float(rec["num_correct"]) / n

    if not by_bench:
        raise RuntimeError(f"No rank*.jsonl evaluation files found in {output_dir}")

    benchmarks = {}
    for bname, idx_to_acc in sorted(by_bench.items()):
        accs = list(idx_to_acc.values())
        benchmarks[bname] = {
            "accuracy_pct": round(100.0 * sum(accs) / len(accs), 2),
            "n_problems": len(accs),
        }

    overall_pct = round(
        sum(v["accuracy_pct"] for v in benchmarks.values()) / len(benchmarks), 2
    )
    summary = {"benchmarks": benchmarks, "avg_pct": overall_pct}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n[eval_math] Aggregated results ({output_dir}):", flush=True)
    for bname, info in benchmarks.items():
        print(f"  {bname:10s}: {info['accuracy_pct']:5.2f}% ({info['n_problems']} problems)", flush=True)
    print(f"  {'Average':10s}: {overall_pct:5.2f}%", flush=True)
    return summary

BENCHMARKS = {
    "aime24": ("HuggingFaceH4/aime_2024", "train", "problem", "answer", 12),
    "aime25": ("yentinglin/aime_2025", "train", "problem", "answer", 12),
    "hmmt25": ("MathArena/hmmt_feb_2025", "train", "problem", "answer", 12),
    "amc23": ("math-ai/amc23", "test", "question", "answer", 12),
    "aime26": ("MathArena/aime_2026", "train", "problem", "answer", 12),
    "math500": ("HuggingFaceH4/MATH-500", "test", "problem", "answer", 4),
}

PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract the content of the last \\boxed{...} expression in text."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = idx
    depth = 0
    end_idx = None
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break
        i += 1
    if end_idx is None:
        return None
    boxed = text[idx : end_idx + 1]
    if boxed.startswith("\\boxed{") and boxed.endswith("}"):
        return boxed[7:-1].strip()
    return None


def grade_answer(predicted: Optional[str], ground_truth: str) -> bool:
    """Grade predicted answer against ground_truth using math_verify."""
    if predicted is None:
        return False
    from math_verify import parse, verify

    try:
        pred_s = predicted if "$" in predicted else f"${predicted}$"
        gt_s = ground_truth if "$" in ground_truth else f"${ground_truth}$"
        return bool(
            verify(
                parse(gt_s, fallback_mode="no_fallback"),
                parse(pred_s, fallback_mode="no_fallback"),
                timeout_seconds=5,
            )
        )
    except Exception:
        p = predicted.replace("$", "").replace(" ", "").lower().strip()
        g = ground_truth.replace("$", "").replace(" ", "").lower().strip()
        return p == g


def load_benchmark_tasks(bench_names: list[str], n_override: Optional[int] = None) -> list[dict]:
    from datasets import load_dataset

    tasks = []
    for name in bench_names:
        if name not in BENCHMARKS:
            raise ValueError(f"Unknown benchmark {name!r}; choose from {sorted(BENCHMARKS)}")
        hf_id, split, p_key, a_key, default_n = BENCHMARKS[name]
        rows = load_dataset(hf_id, split=split)
        n_samp = n_override if n_override is not None else default_n
        for idx, r in enumerate(rows):
            problem = r.get(p_key) or r.get("problem") or r.get("question")
            answer = r.get(a_key) if a_key in r else (r.get("answer") or r.get("solution"))
            tasks.append({
                "benchmark": name,
                "index": idx,
                "problem": problem,
                "answer": str(answer),
                "n": n_samp,
            })
    return tasks


def render_prompt(tokenizer, problem: str, enable_thinking: Optional[bool]) -> str:
    messages = [{"role": "user", "content": problem + PROMPT_SUFFIX}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate EpiC checkpoints on math benchmarks.")
    ap.add_argument("--model", type=str, default="", help="Base HF model ID or local path")
    ap.add_argument("--lora", type=str, default="", help="Optional path to LoRA adapter directory")
    ap.add_argument(
        "--summarize_dir",
        type=str,
        default="",
        help="Aggregate existing rank*.jsonl shards in this directory into summary.json and exit",
    )
    ap.add_argument(
        "--benchmarks",
        type=str,
        default="aime24,aime25,hmmt25,amc23,aime26",
        help="Comma-separated list of benchmarks",
    )
    ap.add_argument(
        "--mode",
        type=str,
        choices=["nt", "t", "instruct"],
        default="nt",
        help="Evaluation chat-template mode: nt (enable_thinking=False), t (True), instruct (standard)",
    )
    ap.add_argument("--output_dir", type=str, default="")
    ap.add_argument("--n_samples", type=int, default=None, help="Override samples per problem")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=38912)
    ap.add_argument("--max_model_len", type=int, default=40960)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world_size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    if args.summarize_dir:
        summarize_results(Path(args.summarize_dir))
        return
    if not args.model or not args.output_dir:
        raise ValueError("--model and --output_dir are required unless --summarize_dir is set.")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    bench_names = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    tasks = load_benchmark_tasks(bench_names, n_override=args.n_samples)
    shard = tasks[args.rank :: args.world_size]

    enable_thinking = {"nt": False, "t": True, "instruct": None}[args.mode]
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    has_lora = bool(args.lora)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_lora=has_lora,
        max_lora_rank=64,
        seed=args.seed,
    )
    lora_req = LoRARequest("epic", 1, args.lora) if has_lora else None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"rank{args.rank}.jsonl"

    by_n: dict[int, list[dict]] = {}
    for task in shard:
        by_n.setdefault(task["n"], []).append(task)

    t0 = time.monotonic()
    scores_by_bench: dict[str, list[float]] = {}
    with out_file.open("w", encoding="utf-8") as fh:
        for n_samp, items in sorted(by_n.items()):
            prompts = [render_prompt(tokenizer, x["problem"], enable_thinking) for x in items]
            sp = SamplingParams(
                n=n_samp,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=-1,
                max_tokens=args.max_tokens,
                seed=args.seed,
            )
            outputs = llm.generate(prompts, sp, lora_request=lora_req)
            for item, out in zip(items, outputs):
                samples = []
                for o in out.outputs:
                    pred = extract_boxed_answer(o.text)
                    correct = grade_answer(pred, item["answer"])
                    samples.append({
                        "correct": correct,
                        "pred": pred,
                        "tokens": len(o.token_ids),
                        "finish": o.finish_reason,
                    })
                acc = sum(s["correct"] for s in samples) / len(samples)
                scores_by_bench.setdefault(item["benchmark"], []).append(acc)
                fh.write(
                    json.dumps({
                        "benchmark": item["benchmark"],
                        "index": item["index"],
                        "answer": item["answer"],
                        "n": n_samp,
                        "num_correct": sum(s["correct"] for s in samples),
                        "samples": samples,
                    })
                    + "\n"
                )

    elapsed = time.monotonic() - t0
    print(f"[eval_math] rank={args.rank}/{args.world_size} done in {elapsed:.1f}s", flush=True)
    for bname, accs in sorted(scores_by_bench.items()):
        print(f"  {bname:10s}: {100.0 * sum(accs) / len(accs):5.2f}% ({len(accs)} problems)", flush=True)


if __name__ == "__main__":
    main()
