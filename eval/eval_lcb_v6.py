"""vLLM generator and isolated test-case grader for LiveCodeBench v6 (test6.jsonl, 175 problems).

Matches the shared decoding protocol (avg@4, T=1.0, top-p=0.95, max_tokens=38,912, seed=42)
and grades completions against public + private test cases using the official LiveCodeBench
`lcb_runner.evaluation.testing_util.run_test` harness.
"""

import argparse
import base64
import json
import multiprocessing
import pickle
import re
import select
import sys
import time
import zlib
from pathlib import Path

import numpy as np

FORMATTING_WITH_STARTER = (
    "### Format: You will use the following starter code to write the solution to the problem "
    "and enclose your code within delimiters.\n```python\n{starter_code}\n```\n\n"
    "### Answer: (use the provided format with backticks)\n\n"
)
FORMATTING_WITHOUT_STARTER = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
    "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes "
    "output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n"
    "### Answer: (use the provided format with backticks)\n\n"
)


def build_lcb_prompt(row: dict) -> str:
    q = row["question_content"]
    starter = (row.get("starter_code") or "").strip()
    fmt = (
        FORMATTING_WITH_STARTER.format(starter_code=row["starter_code"])
        if starter
        else FORMATTING_WITHOUT_STARTER
    )
    return (
        "You are an expert Python programmer. You will be given a question (problem specification) "
        "and will generate a correct Python program that matches the specification and passes all tests.\n\n"
        f"### Question:\n{q}\n\n{fmt}"
    )


def extract_code(raw_text: str) -> str:
    """Strip <think>...</think> if present and extract the final fenced code block."""
    text = raw_text.split("</think>")[-1] if "</think>" in raw_text else raw_text
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else ""


def decode_test_cases(row: dict) -> dict:
    pub = json.loads(row["public_test_cases"])
    priv_raw = row["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))
    tests = pub + priv
    meta = row.get("metadata") or "{}"
    if isinstance(meta, str):
        meta = json.loads(meta) if meta.strip() else {}
    return {
        "input_output": json.dumps({
            "inputs": [t["input"] for t in tests],
            "outputs": [t["output"] for t in tests],
            "fn_name": meta.get("func_name", None),
        })
    }


def run_generate(args):
    if not args.model:
        raise ValueError("--model is required when --mode gen")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    shard = list(enumerate(rows))[args.rank :: args.world_size]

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

    prompts = []
    for _, r in shard:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        try:
            prompts.append(
                tokenizer.apply_chat_template([{"role": "user", "content": build_lcb_prompt(r)}], **kwargs)
            )
        except TypeError:
            kwargs.pop("enable_thinking", None)
            prompts.append(
                tokenizer.apply_chat_template([{"role": "user", "content": build_lcb_prompt(r)}], **kwargs)
            )

    sp = SamplingParams(
        n=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=-1,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"rank{args.rank}.jsonl"

    t0 = time.monotonic()
    outputs = llm.generate(prompts, sp, lora_request=lora_req)
    with out_file.open("w", encoding="utf-8") as fh:
        for (idx, r), out in zip(shard, outputs):
            samples = [
                {
                    "code": extract_code(o.text),
                    "tokens": len(o.token_ids),
                    "finish": o.finish_reason,
                }
                for o in out.outputs
            ]
            fh.write(
                json.dumps({
                    "index": idx,
                    "question_id": r["question_id"],
                    "difficulty": r["difficulty"],
                    "samples": samples,
                })
                + "\n"
            )
    print(f"[eval_lcb_v6 gen] rank={args.rank} wrote {len(shard)} problems in {time.monotonic()-t0:.1f}s")


def _run_test_child(lcb_repo: str, sample_io: dict, code: str, timeout: int, conn):
    if lcb_repo:
        sys.path.insert(0, lcb_repo)
    from lcb_runner.evaluation.testing_util import run_test

    try:
        res, _ = run_test(sample_io, test=code, debug=False, timeout=timeout)
        passed = bool(res) and all(x is True for x in res)
        conn.send((passed, "ok" if passed else "fail"))
    except Exception as e:
        conn.send((False, f"err:{type(e).__name__}"))
    finally:
        conn.close()


def _grade_isolated(lcb_repo: str, jobs: list, max_workers: int) -> dict:
    ctx = multiprocessing.get_context("fork")
    results = {}
    queue = []
    for idx, s_idx, sample_io, code, timeout in jobs:
        if not code.strip():
            results[(idx, s_idx)] = (False, "empty_code")
        else:
            n_tests = len(json.loads(sample_io["input_output"])["inputs"])
            g_timeout = min(max((timeout + 1) * n_tests + 5, 15), 90)
            queue.append((idx, s_idx, sample_io, code, timeout, g_timeout))

    active = []
    pos = 0
    while pos < len(queue) or active:
        while pos < len(queue) and len(active) < max_workers:
            idx, s_idx, sample_io, code, timeout, g_timeout = queue[pos]
            pos += 1
            p_conn, c_conn = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_run_test_child, args=(lcb_repo, sample_io, code, timeout, c_conn))
            proc.start()
            c_conn.close()
            active.append({
                "key": (idx, s_idx),
                "proc": proc,
                "conn": p_conn,
                "deadline": time.monotonic() + g_timeout,
            })

        if not active:
            break
        ready, _, _ = select.select([a["conn"] for a in active], [], [], 0.25)
        ready_set = set(ready)
        now = time.monotonic()
        remaining = []
        for a in active:
            if a["conn"] in ready_set:
                try:
                    passed, status = a["conn"].recv()
                except Exception:
                    passed, status = False, "crash"
                if a["proc"].is_alive():
                    a["proc"].kill()
                a["proc"].join(timeout=2)
                a["conn"].close()
                results[a["key"]] = (passed, status)
            elif not a["proc"].is_alive():
                try:
                    passed, status = a["conn"].recv() if a["conn"].poll(0) else (False, "crash")
                except Exception:
                    passed, status = False, "crash"
                a["proc"].join(timeout=2)
                a["conn"].close()
                results[a["key"]] = (passed, status)
            elif now >= a["deadline"]:
                if a["proc"].is_alive():
                    a["proc"].kill()
                a["proc"].join(timeout=2)
                a["conn"].close()
                results[a["key"]] = (False, "global_timeout")
            else:
                remaining.append(a)
        active = remaining
    return results


def run_grade(args):
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    sample_ios = [decode_test_cases(r) for r in rows]
    out_dir = Path(args.output_dir)

    recs = {}
    for p in sorted(out_dir.glob("rank*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                recs[o["index"]] = o

    if len(recs) != len(rows):
        raise RuntimeError(f"Expected {len(rows)} problems in {out_dir}, found {len(recs)}")

    jobs = [
        (idx, s_idx, sample_ios[idx], s["code"], args.timeout)
        for idx in range(len(rows))
        for s_idx, s in enumerate(recs[idx]["samples"])
    ]
    results = _grade_isolated(args.lcb_repo, jobs, args.workers)

    per_prob_acc, per_prob_passk = [], []
    by_diff = {"easy": [], "medium": [], "hard": []}
    for idx in range(len(rows)):
        rec = recs[idx]
        corr = sum(int(results[(idx, s_idx)][0]) for s_idx in range(len(rec["samples"])))
        acc = corr / len(rec["samples"])
        per_prob_acc.append(acc)
        per_prob_passk.append(1.0 if corr > 0 else 0.0)
        by_diff.setdefault(rec["difficulty"], []).append(acc)

    def _safe_mean_pct(vals: list[float]):
        return float(np.mean(vals) * 100.0) if vals else None

    summary = {
        "n_problems": len(rows),
        "pass1_pct": _safe_mean_pct(per_prob_acc),
        "passk_pct": _safe_mean_pct(per_prob_passk),
        "easy_pct": _safe_mean_pct(by_diff["easy"]),
        "medium_pct": _safe_mean_pct(by_diff["medium"]),
        "hard_pct": _safe_mean_pct(by_diff["hard"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate EpiC checkpoints on LiveCodeBench v6.")
    ap.add_argument("--mode", choices=["gen", "grade"], required=True)
    ap.add_argument("--data", type=str, required=True, help="Path to LiveCodeBench test6.jsonl")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--lora", type=str, default="")
    ap.add_argument("--template_mode", dest="template_mode", choices=["nt", "t", "instruct"], default="nt")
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
    ap.add_argument("--lcb_repo", type=str, default="", help="Path to official LiveCodeBench checkout")
    ap.add_argument("--timeout", type=int, default=6)
    ap.add_argument("--workers", type=int, default=16)
    return ap.parse_args()


def main():
    args = parse_args()
    # Keep --mode clean for gen/grade; pass template_mode into run_generate
    if args.mode == "gen":
        args.mode = args.template_mode
        run_generate(args)
    else:
        run_grade(args)


if __name__ == "__main__":
    main()
