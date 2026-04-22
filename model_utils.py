from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "artifacts_from_lr2" / "lora_adapter_variant20"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "artifacts_from_lr2" / "results" / "run_summary_variant20.json"
DEFAULT_TOPIC = "hybrid recommender systems"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful Russian-language assistant for the topic "
    "'hybrid recommender systems'. Answer clearly, accurately, and in Russian."
)

_MODEL_CACHE: dict[str, Any] = {}


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_adapter_dir() -> Path:
    adapter_dir = Path(os.getenv("NKS_LAB3_ADAPTER_DIR", str(DEFAULT_ADAPTER_DIR))).expanduser().resolve()
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory was not found: {adapter_dir}. "
            "Check NKS_LAB3_ADAPTER_DIR or copy the adapter from LR2."
        )
    return adapter_dir


def resolve_base_model_name(adapter_dir: Path | None = None) -> str:
    adapter_dir = adapter_dir or resolve_adapter_dir()
    adapter_config_path = adapter_dir / "adapter_config.json"
    if not adapter_config_path.exists():
        raise FileNotFoundError(f"adapter_config.json was not found in {adapter_dir}")
    adapter_config = _load_json(adapter_config_path)
    return adapter_config["base_model_name_or_path"]


def resolve_topic() -> str:
    if DEFAULT_SUMMARY_PATH.exists():
        try:
            summary = _load_json(DEFAULT_SUMMARY_PATH)
            topic = summary.get("topic")
            if topic:
                return str(topic)
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    return DEFAULT_TOPIC


def _build_system_prompt() -> str:
    topic = resolve_topic()
    return (
        "You are a helpful Russian-language assistant. "
        f"Your main topic is '{topic}'. "
        "Answer in Russian, stay relevant to the topic, and avoid fabricating facts."
    )


def _pick_torch_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_model_bundle(force_reload: bool = False) -> dict[str, Any]:
    global _MODEL_CACHE

    if _MODEL_CACHE and not force_reload:
        return _MODEL_CACHE

    adapter_dir = resolve_adapter_dir()
    base_model_name = resolve_base_model_name(adapter_dir)
    torch_dtype = _pick_torch_dtype()

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": True,
    }
    if torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))

    if not torch.cuda.is_available():
        model.to("cpu")

    model.eval()
    model.config.pad_token_id = tokenizer.pad_token_id

    _MODEL_CACHE = {
        "model": model,
        "tokenizer": tokenizer,
        "adapter_dir": adapter_dir,
        "base_model_name": base_model_name,
        "system_prompt": _build_system_prompt(),
    }
    return _MODEL_CACHE


def _messages_to_prompt(
    tokenizer: AutoTokenizer,
    message: str,
    history: list[dict[str, str]] | None = None,
) -> str:
    messages = [{"role": "system", "content": _build_system_prompt()}]

    for turn in (history or [])[-6:]:
        user_text = (turn.get("user") or "").strip()
        bot_text = (turn.get("bot") or "").strip()
        if user_text:
            messages.append({"role": "user", "content": user_text})
        if bot_text:
            messages.append({"role": "assistant", "content": bot_text})

    messages.append({"role": "user", "content": message.strip()})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_response(
    message: str,
    history: list[dict[str, str]] | None = None,
    max_new_tokens: int = 384,
    temperature: float = 0.3,
    top_p: float = 0.9,
) -> str:
    bundle = load_model_bundle()
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]

    prompt = _messages_to_prompt(tokenizer, message=message, history=history)
    inputs = tokenizer(prompt, return_tensors="pt")

    target_device = next(model.parameters()).device
    inputs = {name: tensor.to(target_device) for name, tensor in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return response or "Model returned an empty response."
