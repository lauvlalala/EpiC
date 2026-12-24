"""Training entry point for Epistemic Contrastive Self-Distillation (EpiC).

Reproduces all four settings (t2nt, nt2nt, t2t, instruct) with one shared default
hyperparameter configuration (Table 7):
  - Prompt set: siyanzhao/Openthoughts_math_30k_opsd (prompts only; no solutions used)
  - LoRA r=64, alpha=128 on all linear projections
  - AdamW lr=5e-6, linear decay, effective batch size 32, 300 steps, grad clip 0.1
  - Rollout sampling: T=1.1, top-p=0.95, top-k=20, max 1,024 tokens
  - EpiC defaults: alpha=2.0, tau=0.01, M=3.0, exact unclipped forward KL
"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, set_seed
from trl import SFTConfig

from epic.contexts import SETTINGS
from epic.trainer import EpiCTrainer


def configure_pad_token(tokenizer) -> None:
    if tokenizer.pad_token is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        for cand in ("<|finetune_right_pad_id|>", "<|pad|>", "<|end_of_text|>", "<|endoftext|>", "<pad>"):
            cid = tokenizer.convert_tokens_to_ids(cand)
            if cid is not None and cid != tokenizer.eos_token_id and cid != tokenizer.unk_token_id:
                tokenizer.pad_token = cand
                break
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token


def parse_args():
    ap = argparse.ArgumentParser(description="Train a reasoning model with EpiC.")
    ap.add_argument("--model", type=str, required=True, help="HF model ID or local path (e.g. Qwen/Qwen3-4B)")
    ap.add_argument("--setting", type=str, choices=sorted(SETTINGS), required=True, help="Self-distillation regime")
    ap.add_argument("--output_dir", type=str, required=True, help="Directory to save LoRA checkpoints")
    ap.add_argument("--dataset", type=str, default="siyanzhao/Openthoughts_math_30k_opsd")
    ap.add_argument("--dataset_split", type=str, default="train")
    ap.add_argument("--problem_key", type=str, default="problem")

    # EpiC hyperparameters (Table 7 defaults)
    ap.add_argument("--alpha", type=float, default=2.0, help="Contrast strength alpha (>= 0)")
    ap.add_argument("--tau", type=float, default=0.01, help="Plausibility mask threshold tau in (0, 1]")
    ap.add_argument("--clip_m", type=float, default=3.0, help="Log-ratio clipping bound M > 0")

    # Optimization & LoRA hyperparameters (Table 7 defaults)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--per_device_batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=1, help="Set so per_device * grad_accum * num_gpus = 32")
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--max_prompt_length", type=int, default=2048)
    ap.add_argument("--max_completion_length", type=int, default=1024)
    ap.add_argument("--rollout_temperature", type=float, default=1.1)
    ap.add_argument("--rollout_top_p", type=float, default=0.95)
    ap.add_argument("--rollout_top_k", type=int, default=20)
    ap.add_argument("--use_vllm", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.30)
    ap.add_argument("--attn_implementation", type=str, default="flash_attention_2")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    configure_pad_token(tokenizer)

    dataset = load_dataset(args.dataset, split=args.dataset_split)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    train_args = SFTConfig(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        max_grad_norm=0.1,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        logging_steps=5,
        lr_scheduler_type="linear",
        warmup_ratio=0.0,
        bf16=True,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=0,
        model_init_kwargs={
            "torch_dtype": torch.bfloat16,
            "attn_implementation": args.attn_implementation,
            "use_cache": False,
        },
    )

    trainer = EpiCTrainer(
        model=args.model,
        args=train_args,
        setting=args.setting,
        epic_alpha=args.alpha,
        epic_tau=args.tau,
        epic_clip_m=args.clip_m,
        rollout_temperature=args.rollout_temperature,
        rollout_top_p=args.rollout_top_p,
        rollout_top_k=args.rollout_top_k,
        max_completion_length=args.max_completion_length,
        max_prompt_length=args.max_prompt_length,
        use_vllm=args.use_vllm,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        problem_key=args.problem_key,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    if trainer.accelerator.is_main_process:
        tokenizer.save_pretrained(args.output_dir)
        print(f"Saved final EpiC LoRA adapter to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
