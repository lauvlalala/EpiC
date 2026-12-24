"""vLLM evaluation for out-of-domain reasoning benchmarks (SciBench, LogiQA 2.0).

Grading protocol:
  - SciBench: 5% relative numerical tolerance (or symbolic equivalence via math_verify)
  - LogiQA 2.0: objective multiple-choice extraction (A/B/C/D)
  - Decoding: avg@4, T=1.0, top-p=0.95, max_tokens=38,912, seed=42
"""

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Optional

from eval.eval_math import extract_boxed_answer, grade_answer, render_prompt


def _parse_float(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    t = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    t = re.sub(r"\\(mathrm|text|units?)\{[^}]*\}", "", t)
    t = re.sub(r"\\(approx|sim|~)", "", t)
    m_sci = re.search(r"([+-]?\d*\.?\d+)(?:\\times|\\cdot|\*|x)10\^\{?([+-]?\d+)\}?", t)
    if m_sci:
        try:
            return float(m_sci.group(1)) * (10.0 ** int(m_sci.group(2)))
        except Exception:
            pass
    m_pow = re.fullmatch(r"([+-]?)10\^\{?([+-]?\d+)\}?", t)
    if m_pow:
        try:
            sign = -1.0 if m_pow.group(1) == "-" else 1.0
            return sign * (10.0 ** int(m_pow.group(2)))
        except Exception:
            pass
    m_frac = re.search(r"([+-]?)\\d?frac\{([+-]?\d*\.?\d+)\}\{([+-]?\d*\.?\d+)\}", t)
    if m_frac:
        try:
            sign = -1.0 if m_frac.group(1) == "-" else 1.0
            den = float(m_frac.group(3))
            if den != 0:
                return sign * float(m_frac.group(2)) / den
        except Exception:
            pass
    m_num = re.search(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)", t)
    if m_num:
        try:
            v = float(m_num.group(1))
            if math.isfinite(v):
                return v
        except Exception:
            pass
    return None


def _extract_mcq(text: str) -> Optional[str]:
    boxed = extract_boxed_answer(text)
    if boxed is not None:
        cleaned = re.sub(r"\\(text|textbf|mathrm|mathbf)\{([^}]*)\}", r"\2", boxed).strip()
        m = re.match(r"^\(?([A-Da-d])\)?(?:[\.\)\s:]|$)", cleaned)
        if m:
            return m.group(1).upper()
        m2 = re.search(r"\b([A-D])\b", cleaned)
        if m2:
            return m2.group(1).upper()
    tail = text[-250:]
    m = re.findall(
        r"(?:answer|option)\s*(?:is)?\s*:?\s*\*{0,2}\(?([A-D])\)?\*{0,2}\b",
        tail,
        re.IGNORECASE,
    )
    if m:
        return m[-1].upper()
    return None


def grade_ood(kind: str, text: str, gold: str, gold_latex: str = "") -> bool:
    """Grade one generated response for 'math', 'sci' (SciBench), or 'mcq' (LogiQA 2.0)."""
    if kind == "math":
        pred = extract_boxed_answer(text)
        return grade_answer(pred, gold) if pred is not None else False
    if kind == "sci":
        pred = extract_boxed_answer(text)
        if pred is None:
            return False
        p_val = _parse_float(pred)
        g_val = _parse_float(gold)
        if p_val is not None and g_val is not None:
            if abs(g_val) < 1e-12:
                return abs(p_val - g_val) <= 1e-4
            if abs(p_val - g_val) <= 0.05 * abs(g_val):
                return True
        if gold_latex and grade_answer(pred, gold_latex):
            return True
        return grade_answer(pred, gold)
    if kind == "mcq":
        pred = _extract_mcq(text)
        return pred == gold.strip().upper()
    raise ValueError(f"Unknown OOD grading kind: {kind!r}")


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate EpiC checkpoints on OOD JSONL suites.")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--lora", type=str, default="")
    ap.add_argument(
        "--suite",
        type=str,
        required=True,
        help="Path to OOD JSONL file with fields {benchmark, index, kind, prompt, answer, n}",
    )
    ap.add_argument("--mode", type=str, choices=["nt", "t", "instruct"], default="nt")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--n_samples", type=int, default=4)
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
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tasks = [json.loads(line) for line in Path(args.suite).read_text().splitlines() if line.strip()]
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
    for x in shard:
        by_n.setdefault(int(x.get("n", args.n_samples)), []).append(x)

    t0 = time.monotonic()
    scores_by_bench: dict[str, list[float]] = {}
    with out_file.open("w", encoding="utf-8") as fh:
        for n_samp, items in sorted(by_n.items()):
            prompts = []
            for x in items:
                if "Please reason step by step" not in x["prompt"]:
                    prompts.append(render_prompt(tokenizer, x["prompt"], enable_thinking))
                else:
                    kwargs = {"tokenize": False, "add_generation_prompt": True}
                    if enable_thinking is not None:
                        kwargs["enable_thinking"] = enable_thinking
                    try:
                        prompts.append(
                            tokenizer.apply_chat_template([{"role": "user", "content": x["prompt"]}], **kwargs)
                        )
                    except TypeError:
                        kwargs.pop("enable_thinking", None)
                        prompts.append(
                            tokenizer.apply_chat_template([{"role": "user", "content": x["prompt"]}], **kwargs)
                        )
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
                    corr = grade_ood(item["kind"], o.text, item["answer"], item.get("answer_latex", ""))
                    samples.append({
                        "correct": bool(corr),
                        "tokens": len(o.token_ids),
                        "finish": o.finish_reason,
                    })
                acc = sum(s["correct"] for s in samples) / len(samples)
                scores_by_bench.setdefault(item["benchmark"], []).append(acc)
                fh.write(
                    json.dumps({
                        "benchmark": item["benchmark"],
                        "index": item["index"],
                        "n": n_samp,
                        "num_correct": sum(s["correct"] for s in samples),
                        "samples": samples,
                    })
                    + "\n"
                )

    elapsed = time.monotonic() - t0
    print(f"[eval_ood] rank={args.rank}/{args.world_size} done in {elapsed:.1f}s", flush=True)
    for bname, accs in sorted(scores_by_bench.items()):
        print(f"  {bname:10s}: {100.0 * sum(accs) / len(accs):5.2f}% ({len(accs)} problems)", flush=True)


if __name__ == "__main__":
    main()
