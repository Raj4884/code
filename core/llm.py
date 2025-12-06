import os
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


def load_hf_llm(model_name: Optional[str] = None, device: Optional[str] = None):
    """Load a lightweight HF causal LM suitable for CPU/GPU inference."""
    model_name = model_name or os.getenv("HF_LLM_MODEL", "HuggingFaceH4/zephyr-7b-beta")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    return tokenizer, model, device


def generate_answer(tokenizer, model, device, prompt: str, max_new_tokens: int = 512) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)