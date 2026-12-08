"""
Brain-Mouth Hybrid Neuro-Symbolic Interface (PPSS + Compact SLM).

Supports:
- Standalone SLM evaluation (`generate_raw` / `generate_one_word`)
- Hybrid Loose-Guided prompting (context + PPSS geometric scaffold)
- Hybrid Tight 1-Pass Constrained Logit Decoding (logsumexp over surface token variants),
  eliminating parametric-prior override and cutting latency by ~2x.
"""

import re


class HybridSLMInterface:
    """Wrapper pairing PPSS ("Brain") with an instruction-tuned SLM ("Mouth") such as Qwen2.5-1.5B-Instruct."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        self.model.eval()

    def generate_raw(self, sys_msg: str, user_msg: str, max_new_tokens: int = 8) -> str:
        """Generate a short lowercase reply without truncating to the first token."""
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            out = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()

    def generate_one_word(self, sys_msg: str, user_msg: str) -> str:
        ans = self.generate_raw(sys_msg, user_msg, max_new_tokens=5)
        m = re.search(r"[a-z]+", ans)
        return m.group(0) if m else ""

    def select_constrained_1pass(self, question: str, scaffold: str, candidates: list) -> str:
        """1-pass constrained logit decoding using logsumexp across case/whitespace BPE variants."""
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the strict surface realizer for the PPSS geometric reasoning core. "
                    "Output ONLY the exact candidate matching the Final verified verdict."
                ),
            },
            {
                "role": "user",
                "content": f"{scaffold}\nQuestion: {question}\nFinal Answer:",
            },
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)
        with self._torch.no_grad():
            logits = self.model(ids).logits[0, -1].float()

        best_cand, best_score = candidates[0], -1e9
        for cand in candidates:
            variants = {cand.lower(), cand.capitalize(), f" {cand.lower()}", f" {cand.capitalize()}"}
            tok_ids = list({self.tokenizer.encode(v, add_special_tokens=False)[0] for v in variants})
            sc = float(self._torch.logsumexp(logits[tok_ids], dim=0).item())
            if sc > best_score:
                best_score, best_cand = sc, cand
        return best_cand
