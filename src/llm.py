"""Shared helpers for loading causal LMs and chatting with them."""

from __future__ import annotations

import torch


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_causal_lm(name: str, device: str | None = None, quant_4bit: bool = False, adapter: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {}
    if quant_4bit:
        if device != "cuda":
            raise RuntimeError("4-bit loading (bitsandbytes) requires CUDA")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = {"": 0}
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kwargs)
    if not quant_4bit:
        model.to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


@torch.no_grad()
def chat(model, tok, messages: list[dict] | list[list[dict]], max_new_tokens: int = 256, temperature: float = 0.0,
         batch_size: int = 8) -> list[str]:
    """Greedy (temperature=0) or sampled chat completion for one or many conversations."""
    convs = messages if messages and isinstance(messages[0], list) else [messages]
    tok.padding_side = "left"
    outs: list[str] = []
    for i in range(0, len(convs), batch_size):
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs[i : i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = model.generate(**enc, **gen_kwargs)
        outs += tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return [o.strip() for o in outs]
