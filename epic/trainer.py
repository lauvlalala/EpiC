"""EpiCTrainer: Epistemic Contrastive Self-Distillation (Algorithm 1).

Implements on-policy self-distillation with:
  1. On-policy student rollouts via colocated vLLM (or HuggingFace generate fallback).
  2. Two gradient-free forward passes of the frozen base model pi_0 (LoRA adapters
     disabled) under deliberative context c_+ and direct context c_-.
  3. Guarded closed-form contrastive target:
       s(v) = log pi_+(v) - log pi_-(v)
       s_tilde(v) = clip(s(v), -M, M) * 1[pi_+(v) >= tau * max_{v'} pi_+(v')]
       pi_alpha(v) proportional to pi_+(v) * exp(alpha * s_tilde(v))
  4. Exact, unclipped token-level forward KL: KL(pi_alpha || pi_theta).
"""

from contextlib import nullcontext
import os
from typing import Any, Optional

import torch
import torch.nn as nn
from accelerate.utils import is_peft_model
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import (
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from trl.import_utils import is_vllm_available
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.utils import empty_cache, ensure_master_addr_port, pad

from epic.contexts import get_setting
from epic.data_collator import EpiCDataCollator
from epic.loss import compute_epic_target_logits, forward_kl_loss

if is_vllm_available():
    from vllm import LLM, SamplingParams


class _BanTokenAtFirstStep(LogitsProcessor):
    """Ban a single token ID only at the first generated position (matching Appendix C.2)."""

    def __init__(self, prompt_len: int, banned_token_id: int):
        self.prompt_len = prompt_len
        self.banned_token_id = banned_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] == self.prompt_len:
            scores[:, self.banned_token_id] = float("-inf")
        return scores


class _VLLMSyncCallback(TrainerCallback):
    """Sync updated student weights to colocated vLLM after each optimizer step."""

    def __init__(self, trainer: "EpiCTrainer"):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if (
            self.trainer.use_vllm
            and state.global_step != self.trainer._last_vllm_sync_step
            and getattr(self.trainer.accelerator, "sync_gradients", True)
        ):
            self.trainer._sync_weights_to_vllm()
            self.trainer._last_vllm_sync_step = state.global_step


class EpiCTrainer(SFTTrainer):
    """On-policy self-distillation trainer for EpiC (Algorithm 1)."""

    def __init__(
        self,
        model,
        args,
        setting: str = "t2nt",
        epic_alpha: float = 2.0,
        epic_tau: float = 0.01,
        epic_clip_m: float = 3.0,
        rollout_temperature: float = 1.1,
        rollout_top_p: float = 0.95,
        rollout_top_k: int = 20,
        max_completion_length: int = 1024,
        max_prompt_length: int = 2048,
        use_vllm: bool = True,
        vllm_gpu_memory_utilization: float = 0.3,
        problem_key: str = "problem",
        train_dataset=None,
        processing_class=None,
        peft_config=None,
        **kwargs,
    ):
        self.setting_spec = get_setting(setting)
        self.epic_alpha = float(epic_alpha)
        self.epic_tau = float(epic_tau)
        self.epic_clip_m = float(epic_clip_m)
        self.rollout_temperature = float(rollout_temperature)
        self.rollout_top_p = float(rollout_top_p)
        self.rollout_top_k = int(rollout_top_k)
        self.max_completion_length = int(max_completion_length)
        self.use_vllm = bool(use_vllm)
        self.vllm_gpu_memory_utilization = float(vllm_gpu_memory_utilization)
        self.problem_key = problem_key
        self._last_vllm_sync_step = -1
        self._lpad_verified = False

        # Ensure dataset columns remain intact for the custom collator
        args.remove_unused_columns = False
        args.dataset_kwargs = {"skip_prepare_dataset": True}

        collator = EpiCDataCollator(
            tokenizer=processing_class,
            setting=setting,
            max_prompt_length=max_prompt_length,
            problem_key=problem_key,
        )

        super().__init__(
            model=model,
            args=args,
            data_collator=collator,
            train_dataset=train_dataset,
            processing_class=processing_class,
            peft_config=peft_config,
            **kwargs,
        )

        if not is_peft_model(self.accelerator.unwrap_model(self.model)):
            raise ValueError(
                "EpiCTrainer expects a PEFT/LoRA student so the frozen base model pi_0 "
                "can be evaluated in-place via disable_adapter() without duplicating weights."
            )

        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            temperature=self.rollout_temperature,
            top_p=self.rollout_top_p,
            top_k=self.rollout_top_k,
            do_sample=True,
            pad_token_id=self.processing_class.pad_token_id,
            eos_token_id=self.processing_class.eos_token_id,
        )

        self.vllm_engine = None
        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError("use_vllm=True requires vllm to be installed.")
            model_name_or_path = (
                model if isinstance(model, str) else self.model.config._name_or_path
            )
            os.environ["RANK"] = str(self.accelerator.process_index)
            os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
            os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
            ensure_master_addr_port()
            self.vllm_engine = LLM(
                model=model_name_or_path,
                tensor_parallel_size=1,
                dtype="bfloat16",
                gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                max_num_seqs=self.args.per_device_train_batch_size
                * self.args.gradient_accumulation_steps,
                max_model_len=max_prompt_length + max_completion_length,
                distributed_executor_backend="external_launcher",
                seed=args.seed + self.accelerator.process_index,
            )
            self.accelerator.wait_for_everyone()
            self.add_callback(_VLLMSyncCallback(self))

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        if self._signature_columns is None:
            self._signature_columns = [self.problem_key]
        elif self.problem_key not in self._signature_columns:
            self._signature_columns.append(self.problem_key)

    # ------------------------------------------------------------------
    # Weight synchronization (student -> colocated vLLM)
    # ------------------------------------------------------------------
    def _sync_fsdp_params_to_vllm(self, module: nn.Module, prefix: str = "", visited=None):
        if visited is None:
            visited = set()
        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            self._sync_fsdp_params_to_vllm(child_module, child_prefix, visited)
        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                llm_model = (
                    self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                )
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    for extra in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
                        full_name = full_name.replace(extra, "")
                    if full_name not in visited:
                        visited.add(full_name)
                        llm_model.load_weights([(full_name, param.data)])

    def _sync_weights_to_vllm(self):
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_ctx = deepspeed.zero.GatheredParameters
        else:
            gather_ctx = nullcontext

        unwrapped = self.accelerator.unwrap_model(self.model)
        with gather_ctx(list(unwrapped.parameters())):
            unwrapped.merge_adapter()
            if self.is_fsdp_enabled:
                self._sync_fsdp_params_to_vllm(self.model)
            else:
                llm_model = (
                    self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                )
                for name, param in unwrapped.named_parameters():
                    name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                    if unwrapped.prefix in name or "original_module" in name:
                        continue
                    name = name.replace("modules_to_save.default.", "")
                    llm_model.load_weights([(name, param.data)])
            unwrapped.unmerge_adapter()

        self.vllm_engine.reset_prefix_cache()

    # ------------------------------------------------------------------
    # On-policy student rollouts
    # ------------------------------------------------------------------
    def _generate_rollouts_vllm(self, inputs: dict[str, Any]):
        device = self.accelerator.device
        tok = self.processing_class
        prompts_text = tok.batch_decode(inputs["student_prompts"], skip_special_tokens=False)
        if tok.pad_token:
            prompts_text = [p.replace(tok.pad_token, "") for p in prompts_text]

        top_k = self.rollout_top_k if self.rollout_top_k > 0 else -1
        close_think_id = (
            tok.convert_tokens_to_ids("</think>")
            if self.setting_spec.ban_close_think_at_pos0
            else None
        )
        ban_close = (
            close_think_id is not None
            and close_think_id >= 0
            and close_think_id != tok.unk_token_id
        )

        if ban_close:
            sp_first = SamplingParams(
                n=1,
                temperature=self.rollout_temperature,
                top_p=self.rollout_top_p,
                top_k=top_k,
                max_tokens=1,
                logit_bias={int(close_think_id): -100.0},
            )
            first_outs = self.vllm_engine.generate(prompts_text, sp_first, use_tqdm=False)
            first_toks = [list(o.outputs[0].token_ids) for o in first_outs]

            completion_ids = [list(ft) for ft in first_toks]
            cont_indices, cont_prompts = [], []
            for idx, (p_str, ft) in enumerate(zip(prompts_text, first_toks)):
                if not ft or (tok.eos_token_id is not None and ft[0] == tok.eos_token_id):
                    continue
                p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
                cont_indices.append(idx)
                cont_prompts.append({"prompt_token_ids": p_ids + ft})

            if cont_prompts and self.max_completion_length > 1:
                sp_rest = SamplingParams(
                    n=1,
                    temperature=self.rollout_temperature,
                    top_p=self.rollout_top_p,
                    top_k=top_k,
                    max_tokens=self.max_completion_length - 1,
                )
                rest_outs = self.vllm_engine.generate(cont_prompts, sp_rest, use_tqdm=False)
                for idx, ro in zip(cont_indices, rest_outs):
                    completion_ids[idx].extend(list(ro.outputs[0].token_ids))
        else:
            sp = SamplingParams(
                n=1,
                temperature=self.rollout_temperature,
                top_p=self.rollout_top_p,
                top_k=top_k,
                max_tokens=self.max_completion_length,
            )
            outs = self.vllm_engine.generate(prompts_text, sp, use_tqdm=False)
            completion_ids = [list(o.outputs[0].token_ids) for o in outs]

        comp_tensors = [
            torch.tensor(ids if ids else [tok.eos_token_id], dtype=torch.long, device=device)
            for ids in completion_ids
        ]
        padded_comp = pad(comp_tensors, padding_value=tok.pad_token_id, padding_side="right")
        student_prompts = inputs["student_prompts"].to(device)
        full_student_ids = torch.cat([student_prompts, padded_comp], dim=1)
        full_student_mask = full_student_ids.ne(tok.pad_token_id).long()
        return full_student_ids, full_student_mask

    def _generate_rollouts_hf(self, model, inputs: dict[str, Any]):
        device = self.accelerator.device
        tok = self.processing_class
        prompt_ids = inputs["student_prompts"].to(device)
        prompt_mask = inputs["student_prompt_attention_mask"].to(device)

        logits_processor = None
        if self.setting_spec.ban_close_think_at_pos0:
            close_think_id = tok.convert_tokens_to_ids("</think>")
            if (
                close_think_id is not None
                and close_think_id >= 0
                and close_think_id != tok.unk_token_id
            ):
                logits_processor = LogitsProcessorList(
                    [_BanTokenAtFirstStep(prompt_ids.shape[1], int(close_think_id))]
                )

        with unwrap_model_for_generation(model, self.accelerator) as unwrapped:
            orig_cache = unwrapped.config.use_cache
            unwrapped.config.use_cache = True
            try:
                out = unwrapped.generate(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    generation_config=self.generation_config,
                    logits_processor=logits_processor,
                    use_cache=True,
                )
            finally:
                unwrapped.config.use_cache = orig_cache
        mask = out.ne(tok.pad_token_id).long()
        return out, mask

    # ------------------------------------------------------------------
    # Training step & Algorithm 1 loss
    # ------------------------------------------------------------------
    def training_step(
        self, model: nn.Module, inputs: dict[str, Any], num_items_in_batch: Optional[int] = None
    ) -> torch.Tensor:
        if self.use_vllm:
            full_student_ids, full_student_mask = self._generate_rollouts_vllm(inputs)
        else:
            full_student_ids, full_student_mask = self._generate_rollouts_hf(model, inputs)

        stu_plen = inputs["student_prompt_length"]
        completion_ids = full_student_ids[:, stu_plen:]
        pad_id = self.processing_class.pad_token_id

        inputs["student_input_ids"] = full_student_ids
        inputs["student_attention_mask"] = full_student_mask
        inputs["completion_ids"] = completion_ids

        labels = full_student_ids.clone()
        labels[:, :stu_plen] = -100
        if pad_id is not None:
            labels[labels == pad_id] = -100
        inputs["labels"] = labels

        if not self._lpad_verified and pad_id is not None:
            n_stu_pad = int((full_student_ids[:, stu_plen - 1] == pad_id).sum().item())
            n_pos_pad = int((inputs["pos_prompts"][:, inputs["pos_prompt_length"] - 1] == pad_id).sum().item())
            n_neg_pad = int((inputs["neg_prompts"][:, inputs["neg_prompt_length"] - 1] == pad_id).sum().item())
            if n_stu_pad or n_pos_pad or n_neg_pad:
                raise RuntimeError(
                    f"Left-padding alignment check failed at prompt boundary: "
                    f"student={n_stu_pad}, pos={n_pos_pad}, neg={n_neg_pad}"
                )
            self._lpad_verified = True

        return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)

    def _frozen_context_logits(
        self, model: nn.Module, prompt_ids: torch.Tensor, completion_ids: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate frozen base model pi_0 (LoRA disabled) over [prompt || completion]."""
        ids = torch.cat([prompt_ids.to(completion_ids.device), completion_ids], dim=1)
        att = ids.ne(self.processing_class.pad_token_id).long()
        n_comp = completion_ids.shape[1]
        with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
            out = model(
                input_ids=ids,
                attention_mask=att,
                use_cache=False,
                logits_to_keep=n_comp + 1,
            )
            return out.logits[:, :-1, :]

    def compute_loss(
        self, model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch=None
    ):
        stu_plen = inputs["student_prompt_length"]
        completion_ids = inputs["completion_ids"]
        shifted_labels = inputs["labels"][:, stu_plen:]
        n_comp = completion_ids.shape[1]

        # 1. Student forward pass (with gradient)
        out_stu = model(
            input_ids=inputs["student_input_ids"],
            attention_mask=inputs["student_attention_mask"],
            use_cache=False,
            logits_to_keep=n_comp + 1,
        )
        student_logits = out_stu.logits[:, :-1, :]
        del out_stu

        # 2. Two gradient-free forward passes of frozen pi_0 under c_+ and c_-
        pos_logits = self._frozen_context_logits(model, inputs["pos_prompts"], completion_ids)
        if self.epic_alpha > 0.0:
            neg_logits = self._frozen_context_logits(model, inputs["neg_prompts"], completion_ids)
        else:
            neg_logits = pos_logits

        # 3. Guarded closed-form static target pi_alpha
        target_logits = compute_epic_target_logits(
            pos_logits=pos_logits,
            neg_logits=neg_logits,
            alpha=self.epic_alpha,
            tau=self.epic_tau,
            clip_m=self.epic_clip_m,
        )
        del pos_logits, neg_logits

        # 4. Exact, unclipped forward KL loss
        loss = forward_kl_loss(
            student_logits=student_logits,
            target_logits=target_logits,
            labels=shifted_labels,
        )
        del student_logits, target_logits
        empty_cache()

        if return_outputs:
            return loss, {"loss": loss}
        return loss
