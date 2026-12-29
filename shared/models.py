"""Các mô hình chạy tại máy. Không gửi câu hỏi hay tài liệu qua Internet."""
from functools import lru_cache
import numpy as np

E5 = "intfloat/multilingual-e5-small"
CROSS = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"


@lru_cache(maxsize=4)
def load(name, kind):
    from pathlib import Path
    from huggingface_hub import snapshot_download
    if not Path(name).is_dir():
        name = snapshot_download(name, allow_patterns=["*.json","model*.safetensors","*.txt","*.model"])
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cls = dict(encoder=AutoModel, cross=AutoModelForSequenceClassification, llm=AutoModelForCausalLM)[kind]
    return AutoTokenizer.from_pretrained(name), cls.from_pretrained(name, use_safetensors=True).eval()


def encode(texts, name=E5, query=False, cross_query=None):
    import torch
    cross = cross_query is not None
    tok, model = load(name, "cross" if cross else "encoder")
    prefix = ""
    if not cross and "e5" in name.lower():
        prefix = "query: " if query else "passage: "
    rows = []
    with torch.inference_mode():
        for i in range(0, len(texts), 16):
            batch = [prefix + t for t in texts[i:i+16]]
            args = ([cross_query]*len(batch), batch) if cross else (batch,)
            inputs = tok(*args, padding=True, truncation=True, max_length=512, return_tensors="pt")
            out = model(**inputs)
            if cross:
                vec = out.logits[:, -1]
            else:
                mask = inputs.attention_mask.unsqueeze(-1)
                vec = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
                vec = torch.nn.functional.normalize(vec)
            rows.append(vec.numpy())
    return np.concatenate(rows).astype("float32")


def generate(prompt, model_name=QWEN):
    import torch
    tok, model = load(model_name, "llm")
    msg = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False, return_tensors="pt")
    with torch.inference_mode():
        seq = model.generate(**ids, max_new_tokens=100, do_sample=False)
    n = ids.input_ids.shape[1]
    return tok.decode(seq[0, n:], skip_special_tokens=True).strip(), n
