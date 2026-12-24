"""Unit tests for EpiC contexts, collator alignment, target math, loss, and metrics."""

import json
import math
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from epic.contexts import (
    DIRECT_PREFIX,
    REFLECTIVE_PREFIX,
    SETTINGS,
    build_setting_prompts,
)
from epic.data_collator import EpiCDataCollator
from epic.loss import compute_epic_target_logits, forward_kl_loss
from epic.metrics import PATTERNS, count_reflections
from eval.eval_math import extract_boxed_answer, summarize_results


class _DummyTokenizer:
    """Minimal mock tokenizer supporting apply_chat_template and left-padding."""

    def __init__(self):
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1
        self.padding_side = "right"
        self._vocab = {"<pad>": 0, "<eos>": 1}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        user = messages[0]["content"]
        if enable_thinking is True:
            return f"<user>{user}</user><assistant>"
        if enable_thinking is False:
            return f"<user>{user}</user><assistant><think>\n\n</think>\n\n"
        return f"<user>{user}</user><assistant>"

    def _encode_one(self, text: str) -> list[int]:
        ids = []
        for tok in text.split():
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
            ids.append(self._vocab[tok])
        return ids

    def __call__(self, texts, padding=False, truncation=True, max_length=2048, return_tensors=None):
        encoded = [self._encode_one(t)[:max_length] for t in texts]
        if padding == "max_length":
            out_ids, out_mask = [], []
            for ids in encoded:
                pad_len = max_length - len(ids)
                if self.padding_side == "left":
                    out_ids.append([self.pad_token_id] * pad_len + ids)
                    out_mask.append([0] * pad_len + [1] * len(ids))
                else:
                    out_ids.append(ids + [self.pad_token_id] * pad_len)
                    out_mask.append([1] * len(ids) + [0] * pad_len)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor(out_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(out_mask, dtype=torch.long),
                }
            return {"input_ids": out_ids, "attention_mask": out_mask}
        return {"input_ids": encoded}


def test_four_canonical_settings():
    assert set(SETTINGS.keys()) == {"t2nt", "nt2nt", "t2t", "instruct"}
    tok = _DummyTokenizer()

    # t2nt: student NT, pos T+<think>\n, neg NT
    p_t2nt = build_setting_prompts(tok, "2+2=?", "t2nt")
    assert p_t2nt["student"] == p_t2nt["neg"]
    assert p_t2nt["pos"].endswith("<think>\n")
    assert REFLECTIVE_PREFIX not in p_t2nt["pos"]

    # nt2nt: student NT, pos NT+u_+, neg NT
    p_nt2nt = build_setting_prompts(tok, "2+2=?", "nt2nt")
    assert p_nt2nt["student"] == p_nt2nt["neg"]
    assert p_nt2nt["pos"].endswith(REFLECTIVE_PREFIX)

    # t2t: student T+<think>\n, pos T+<think>\n, neg T+<think>\n+u_-
    p_t2t = build_setting_prompts(tok, "2+2=?", "t2t")
    assert p_t2t["student"] == p_t2t["pos"]
    assert p_t2t["pos"].endswith("<think>\n")
    assert p_t2t["neg"].endswith("<think>\n" + DIRECT_PREFIX)

    # instruct: standard student, pos Standard+u_+, neg Standard+u_-
    p_inst = build_setting_prompts(tok, "2+2=?", "instruct")
    assert p_inst["pos"].endswith(REFLECTIVE_PREFIX)
    assert p_inst["neg"].endswith(DIRECT_PREFIX)
    assert REFLECTIVE_PREFIX not in p_inst["student"]
    assert DIRECT_PREFIX not in p_inst["student"]


def test_collator_left_padding_boundary_alignment():
    tok = _DummyTokenizer()
    collator = EpiCDataCollator(tok, setting="instruct")
    batch = collator([
        {"problem": "short"},
        {"problem": "a much longer problem statement with many extra words here"},
    ])
    assert tok.padding_side == "left"
    # Final column of every prompt tensor must never be pad_token_id
    assert int((batch["student_prompts"][:, -1] == tok.pad_token_id).sum()) == 0
    assert int((batch["pos_prompts"][:, -1] == tok.pad_token_id).sum()) == 0
    assert int((batch["neg_prompts"][:, -1] == tok.pad_token_id).sum()) == 0
    # Shorter row must be left-padded at column 0
    assert int(batch["student_prompts"][0, 0]) == tok.pad_token_id


def test_epic_target_alpha_zero_recovers_pi_plus():
    torch.manual_seed(0)
    pos = torch.randn(2, 5, 32)
    neg = torch.randn(2, 5, 32)
    target = compute_epic_target_logits(pos, neg, alpha=0.0, tau=0.01, clip_m=3.0)
    expected = F.log_softmax(pos, dim=-1)
    assert torch.allclose(target, expected, atol=1e-6)


def test_epic_target_guardrails_and_closed_form():
    # Construct controlled logits with one high-prob token, one plausible token, one tail token
    lp_pos = torch.log(torch.tensor([[0.70, 0.299, 0.001]], dtype=torch.float32))
    lp_neg = torch.log(torch.tensor([[0.80, 0.199999, 1e-6]], dtype=torch.float32))
    # With tau=0.01: threshold = 0.01 * 0.70 = 0.007 -> token 2 (0.001) is masked out!
    # For token 0 & 1: log-ratio within [-3, 3]
    alpha = 2.0
    out = compute_epic_target_logits(lp_pos, lp_neg, alpha=alpha, tau=0.01, clip_m=3.0)
    s0 = lp_pos[0, 0] - lp_neg[0, 0]
    s1 = lp_pos[0, 1] - lp_neg[0, 1]
    s2 = 0.0  # masked by plausibility threshold
    ref = F.log_softmax(lp_pos + alpha * torch.tensor([[s0, s1, s2]]), dim=-1)
    assert torch.allclose(out, ref, atol=1e-6)
    # Token 1 (favored by c_+ over c_-) gets amplified relative to token 0
    assert out[0, 1] - out[0, 0] > lp_pos[0, 1] - lp_pos[0, 0]


def test_forward_kl_loss_exact_and_differentiable():
    torch.manual_seed(42)
    stu = torch.randn(2, 4, 16, requires_grad=True)
    pos = torch.randn(2, 4, 16)
    neg = torch.randn(2, 4, 16)
    tgt = compute_epic_target_logits(pos, neg, alpha=2.0)
    labels = torch.tensor([[1, 2, -100, -100], [3, 4, 5, -100]])

    loss = forward_kl_loss(stu, tgt, labels=labels)
    assert loss.item() > 0.0
    loss.backward()
    assert stu.grad is not None
    # Masked positions must have exact zero gradient
    assert torch.all(stu.grad[0, 2:] == 0.0)
    assert torch.all(stu.grad[1, 3:] == 0.0)
    # Zero loss when student exactly matches target
    zero_loss = forward_kl_loss(tgt.detach().clone(), tgt, labels=labels)
    assert zero_loss.item() < 1e-6


def test_reflection_metrics_table4_lexicon():
    assert len(PATTERNS) == 8
    text = "Wait, let me double-check this step. Hmm, alternatively, maybe we should verify it; however, check again."
    res = count_reflections(text, n_tokens=500)
    assert res["counts"]["wait"] == 1
    assert res["counts"]["let_me"] == 1
    assert res["counts"]["check"] == 2  # double-check + check
    assert res["counts"]["hmm"] == 1
    assert res["counts"]["alternatively"] == 1
    assert res["counts"]["maybe"] == 1
    assert res["counts"]["verify"] == 1
    assert res["counts"]["however"] == 1
    assert res["total"] == 9
    assert math.isclose(res["per_1k"], 18.0, rel_tol=1e-6)


def test_eval_math_extract_and_summarize():
    assert extract_boxed_answer(r"Thus the answer is \boxed{\frac{3}{4}}.") == r"\frac{3}{4}"
    assert extract_boxed_answer("No boxed answer") is None
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        (out_dir / "rank0.jsonl").write_text(
            json.dumps({"benchmark": "aime24", "index": 0, "n": 4, "num_correct": 4}) + "\n"
            + json.dumps({"benchmark": "aime25", "index": 0, "n": 4, "num_correct": 2}) + "\n",
            encoding="utf-8",
        )
        (out_dir / "rank1.jsonl").write_text(
            json.dumps({"benchmark": "aime24", "index": 1, "n": 4, "num_correct": 2}) + "\n"
            + json.dumps({"benchmark": "aime25", "index": 1, "n": 4, "num_correct": 0}) + "\n",
            encoding="utf-8",
        )
        summary = summarize_results(out_dir)
        assert summary["benchmarks"]["aime24"]["accuracy_pct"] == 75.0
        assert summary["benchmarks"]["aime25"]["accuracy_pct"] == 25.0
        assert summary["avg_pct"] == 50.0
        assert (out_dir / "summary.json").exists()


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"PASS: {_name}")
    print("ALL TESTS PASSED.")
