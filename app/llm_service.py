"""GPT-2 inference helpers for Module 9 and Assignment 5."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Lock

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL = "openai-community/gpt2"
QA_MODEL_DIRECTORY = Path("models/gpt2_qa")
RL_MODEL_DIRECTORY = Path(
    os.getenv("RL_MODEL_DIRECTORY", "models/gpt2_format_rl")
)
RESPONSE_PREFIX = "That is a great question."
RESPONSE_SUFFIX = "Let me know if you have any other questions."

_load_lock = Lock()
_model = None
_tokenizer = None
_model_source = None


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _checkpoint_exists(directory: Path) -> bool:
    return (directory / "config.json").is_file()


def preferred_model_source() -> str:
    """Choose the most advanced locally available training stage."""
    if _checkpoint_exists(RL_MODEL_DIRECTORY):
        return str(RL_MODEL_DIRECTORY)
    if _checkpoint_exists(QA_MODEL_DIRECTORY):
        return str(QA_MODEL_DIRECTORY)
    return BASE_MODEL


def get_llm():
    """Lazily load the RL checkpoint, falling back to the Module 9 GPT-2 model."""
    global _model, _tokenizer, _model_source

    if _model is None:
        with _load_lock:
            if _model is None:
                source = preferred_model_source()
                tokenizer = AutoTokenizer.from_pretrained(source)
                tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
                model = AutoModelForCausalLM.from_pretrained(source).to(_device())
                model.eval()

                _tokenizer = tokenizer
                _model = model
                _model_source = source

    return _tokenizer, _model, _model_source


def apply_response_format(text: str) -> str:
    """Make the API response obey the same format used by the RL reward."""
    response = text.strip()
    if response.startswith(RESPONSE_PREFIX):
        response = response[len(RESPONSE_PREFIX):].strip()
    if response.endswith(RESPONSE_SUFFIX):
        response = response[:-len(RESPONSE_SUFFIX)].strip()
    parts = [RESPONSE_PREFIX]
    if response:
        parts.append(response)
    parts.append(RESPONSE_SUFFIX)
    return " ".join(parts)


def generate_with_llm(
    prompt: str,
    max_new_tokens: int,
    formatted: bool = False,
) -> tuple[str, str]:
    """Generate a completion and return it with the model source used."""
    tokenizer, model, source = get_llm()
    model_prompt = f"Question: {prompt.strip()}\nAnswer:"
    inputs = tokenizer(model_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    completion_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    completion = tokenizer.decode(
        completion_ids,
        skip_special_tokens=True,
    ).strip()
    if formatted:
        completion = apply_response_format(completion)
    return completion, source
