from __future__ import annotations
from typing import List, Dict, Any
import torch


def generate_text(
    tokenizer,
    model,
    prompt: str,
    gen_cfg: Dict[str, Any],
) -> List[str]:
    """
    Generate text from a prompt using a causal LM (Mini-GPT).

    gen_cfg expected keys:
      - max_new_tokens (int)
      - temperature (float)
      - top_p (float)
      - num_return_sequences (int)
      - repetition_penalty (float)
      - do_sample (bool)  [optional]
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    device = next(model.parameters()).device

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    do_sample = gen_cfg.get("do_sample", True)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=do_sample,
            max_new_tokens=int(gen_cfg.get("max_new_tokens", 80)),
            temperature=float(gen_cfg.get("temperature", 0.9)),
            top_p=float(gen_cfg.get("top_p", 0.95)),
            num_return_sequences=int(gen_cfg.get("num_return_sequences", 1)),
            repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.1)),
            pad_token_id=tokenizer.eos_token_id,
        )

    results = []
    for out in outputs:
        text = tokenizer.decode(out, skip_special_tokens=True)
        results.append(text)

    return results
