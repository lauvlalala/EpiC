"""Canonical EpiC context pairs (c_+, c_-) across the four self-distillation settings.

Follows Table 6 and Appendix C.2 of:
"What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast"
"""

from dataclasses import dataclass
from typing import Optional

PROMPT_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)

# Fixed assistant opening prefixes applied exclusively to the frozen model pi_0
# during training (never to the trainable student or at inference time).
REFLECTIVE_PREFIX = (
    "Okay, let me slow down and think through this carefully instead of rushing to a formula. "
    "First, let me read every condition of the problem closely and see what is really going on. "
    "Maybe I can try a small example to build intuition, check each step as I go, "
    "and reconsider if anything looks off. Hmm. "
)

DIRECT_PREFIX = (
    "I already know how to solve this, so I will just write out one straightforward derivation "
    "without pausing to question or recheck my steps. "
)


@dataclass(frozen=True)
class ContextSpec:
    """Specifies how a single prompt side (student, c_+, or c_-) is formatted."""

    enable_thinking: Optional[bool]  # True/False for hybrid templates; None for standard instruct
    open_think_tag: bool = False
    assistant_prefix: str = ""


@dataclass(frozen=True)
class SettingSpec:
    """Complete context specification for one EpiC self-distillation regime."""

    name: str
    student: ContextSpec
    pos: ContextSpec  # Deliberative context c_+
    neg: ContextSpec  # Direct context c_-
    ban_close_think_at_pos0: bool = False


SETTINGS: dict[str, SettingSpec] = {
    # Cross-mode (T -> NT): student in NT, c_+ = native T, c_- = native NT
    "t2nt": SettingSpec(
        name="t2nt",
        student=ContextSpec(enable_thinking=False, open_think_tag=False),
        pos=ContextSpec(enable_thinking=True, open_think_tag=True),
        neg=ContextSpec(enable_thinking=False, open_think_tag=False),
        ban_close_think_at_pos0=True,
    ),
    # Strict Non-Thinking (NT -> NT): student in NT, c_+ = NT + u_+, c_- = NT
    "nt2nt": SettingSpec(
        name="nt2nt",
        student=ContextSpec(enable_thinking=False, open_think_tag=False),
        pos=ContextSpec(
            enable_thinking=False,
            open_think_tag=False,
            assistant_prefix=REFLECTIVE_PREFIX,
        ),
        neg=ContextSpec(enable_thinking=False, open_think_tag=False),
        ban_close_think_at_pos0=False,
    ),
    # Strict Thinking (T -> T): student in T, c_+ = native T, c_- = T + u_-
    "t2t": SettingSpec(
        name="t2t",
        student=ContextSpec(enable_thinking=True, open_think_tag=True),
        pos=ContextSpec(enable_thinking=True, open_think_tag=True),
        neg=ContextSpec(
            enable_thinking=True,
            open_think_tag=True,
            assistant_prefix=DIRECT_PREFIX,
        ),
        ban_close_think_at_pos0=True,
    ),
    # Pure Instruction-Tuned (Instruct): standard template, c_+ = Standard + u_+, c_- = Standard + u_-
    "instruct": SettingSpec(
        name="instruct",
        student=ContextSpec(enable_thinking=None, open_think_tag=False),
        pos=ContextSpec(
            enable_thinking=None,
            open_think_tag=False,
            assistant_prefix=REFLECTIVE_PREFIX,
        ),
        neg=ContextSpec(
            enable_thinking=None,
            open_think_tag=False,
            assistant_prefix=DIRECT_PREFIX,
        ),
        ban_close_think_at_pos0=False,
    ),
}


def get_setting(name: str) -> SettingSpec:
    key = name.strip().lower()
    if key not in SETTINGS:
        raise ValueError(
            f"Unknown setting {name!r}; expected one of {sorted(SETTINGS)}."
        )
    return SETTINGS[key]


def format_problem_message(problem: str) -> str:
    return f"Problem: {problem}{PROMPT_SUFFIX}"


def render_context_prompt(tokenizer, problem: str, ctx: ContextSpec) -> str:
    """Render one problem under a given ContextSpec using the model's chat template."""
    messages = [{"role": "user", "content": format_problem_message(problem)}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if ctx.enable_thinking is not None:
        kwargs["enable_thinking"] = ctx.enable_thinking
    try:
        prompt = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Fallback for chat templates that do not accept enable_thinking
        kwargs.pop("enable_thinking", None)
        prompt = tokenizer.apply_chat_template(messages, **kwargs)

    if ctx.open_think_tag and not prompt.endswith("<think>\n"):
        prompt = prompt + "<think>\n"

    if ctx.assistant_prefix:
        prompt = prompt + ctx.assistant_prefix

    return prompt


def build_setting_prompts(tokenizer, problem: str, setting_name: str) -> dict[str, str]:
    """Return rendered (student, pos, neg) prompt strings for a problem."""
    spec = get_setting(setting_name)
    return {
        "student": render_context_prompt(tokenizer, problem, spec.student),
        "pos": render_context_prompt(tokenizer, problem, spec.pos),
        "neg": render_context_prompt(tokenizer, problem, spec.neg),
    }
