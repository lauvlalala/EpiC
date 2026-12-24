"""Solution-free data collator for EpiC self-distillation.

Left-pads student, deliberative (c_+), and direct (c_-) prompts independently so
every response continuation starts at the exact same token column on all three sides.
"""

from typing import Any

from epic.contexts import build_setting_prompts


class EpiCDataCollator:
    """Collate math prompts into aligned left-padded student, c_+, and c_- batches."""

    def __init__(
        self,
        tokenizer,
        setting: str,
        max_prompt_length: int = 2048,
        problem_key: str = "problem",
    ):
        self.tokenizer = tokenizer
        self.setting = setting
        self.max_prompt_length = max_prompt_length
        self.problem_key = problem_key
        self.tokenizer.padding_side = "left"

    def _encode_left_padded(self, texts: list[str]):
        unpadded = self.tokenizer(
            texts,
            padding=False,
            truncation=True,
            max_length=self.max_prompt_length,
        )
        max_len = max(len(ids) for ids in unpadded["input_ids"])
        encoded = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return encoded["input_ids"], encoded["attention_mask"], max_len

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        student_texts, pos_texts, neg_texts = [], [], []
        for feat in features:
            problem = feat[self.problem_key]
            rendered = build_setting_prompts(self.tokenizer, problem, self.setting)
            student_texts.append(rendered["student"])
            pos_texts.append(rendered["pos"])
            neg_texts.append(rendered["neg"])

        stu_ids, stu_mask, stu_len = self._encode_left_padded(student_texts)
        pos_ids, pos_mask, pos_len = self._encode_left_padded(pos_texts)
        neg_ids, neg_mask, neg_len = self._encode_left_padded(neg_texts)

        return {
            "student_prompts": stu_ids,
            "student_prompt_attention_mask": stu_mask,
            "student_prompt_length": stu_len,
            "pos_prompts": pos_ids,
            "pos_prompt_attention_mask": pos_mask,
            "pos_prompt_length": pos_len,
            "neg_prompts": neg_ids,
            "neg_prompt_attention_mask": neg_mask,
            "neg_prompt_length": neg_len,
        }
