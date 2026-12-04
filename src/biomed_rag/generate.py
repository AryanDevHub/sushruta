"""
Block 3 — generation backends.

SEAM 4: every backend exposes exactly `generate(prompt) -> str`. Swapping in
vLLM is a new class in this file and a config value, nothing else.
"""
import os


class EchoGenerator:
    """No-model backend for wiring tests. Always abstains."""

    name = "echo"

    def generate(self, prompt):
        return '{"abstain": true, "reason": "echo backend, no model", "sentences": []}'


class TransformersGenerator:
    """4-bit NF4 via bitsandbytes. T4 is Turing: fp16 compute, no bf16."""

    def __init__(self, model_id, max_new_tokens=384, temperature=0.0,
                 compute_dtype="float16", logger=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.name = f"{model_id}@4bit-nf4"
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=getattr(torch, compute_dtype),
        )
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=quant, device_map="auto",
        )
        self.model.eval()
        if logger:
            dev = {p.device for p in self.model.parameters()}
            logger.info(f"loaded {self.name} on {sorted(str(d) for d in dev)}")

    def generate(self, prompt):
        import torch

        msgs = [{"role": "user", "content": prompt}]
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        enc = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                pad_token_id=self.tok.eos_token_id,
            )
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


class OpenAIGenerator:
    """Hosted-demo generator only. Never the evaluated system (plan Risk 1)."""

    def __init__(self, model="gpt-4o-mini", max_new_tokens=384, temperature=0.0, api_key=None):
        from openai import OpenAI

        self.name = f"api:{model}"
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def generate(self, prompt):
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        return r.choices[0].message.content or ""


def get_generator(cfg, backend=None, logger=None):
    g = cfg["generation"]
    backend = backend or g["backend"]
    if backend == "echo":
        return EchoGenerator()
    if backend == "openai_api":
        return OpenAIGenerator(g["api_model"], g["max_new_tokens"], g["temperature"])
    if backend == "transformers_4bit":
        return TransformersGenerator(
            g["model"], g["max_new_tokens"], g["temperature"], g["compute_dtype"], logger
        )
    raise ValueError(f"unknown generation backend: {backend}")
