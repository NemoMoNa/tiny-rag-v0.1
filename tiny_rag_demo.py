#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tiny-RAG v0.1 demo script

- Embeddings: intfloat/multilingual-e5-small (SentenceTransformers, normalized)
- Vector store: FAISS (IndexFlatIP → cosine)
- Generator: TinyLlama/TinyLlama-1.1B-Chat-v1.0 (4-bit if available)
- Eval: keyword containment accuracy + records JSON

Note:
- Model weights are not included. They are downloaded at runtime.
- bitsandbytes 4-bit may not be available on some environments; this script falls back automatically.
"""

import os, json, sys, textwrap
import numpy as np

# Optional: install in Colab-style
if os.environ.get("TINYRAG_COLAB_PIP", "0") == "1":
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers", "accelerate", "bitsandbytes",
                    "faiss-cpu", "sentence-transformers", "datasets"], check=False)

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------------------- 1) Docs --------------------
# Try to read docs from ./data/docs.txt (one sentence per line); else use defaults.
DOCS_PATH = os.path.join(os.path.dirname(__file__), "data", "docs.txt")

if os.path.exists(DOCS_PATH):
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        docs = [line.strip() for line in f if line.strip()]
else:
    docs = [
        "LoRAは低ランク行列で大規模モデルの微調整コストを下げる手法。",
        "RAGは外部知識を検索してプロンプトに追加する生成パターン。",
        "BLEUやBERTScoreは生成品質の自動評価指標。",
        "ChatTemplateは会話形式をトークナイザに適合させるためのテンプレ。",
        "FAISSはベクトル近傍検索ライブラリで高速に検索できる。",
        "TinyLlama-1.1B-Chatは軽量な指示追従モデル。",
        "MPSはApple SiliconのMetalバックエンド、PyTorchで使える。"
    ]

print(f"[info] docs: {len(docs)} sentences")

# -------------------- 2) Embeddings --------------------
embedder = SentenceTransformer("intfloat/multilingual-e5-small")

def to_emb(texts):
    # E5 family recommends prefix "query:" / "passage:", but we keep minimal here.
    return embedder.encode(texts, normalize_embeddings=True)

emb = to_emb(docs)
emb_np = np.array(emb, dtype="float32")
dim = emb_np.shape[1]
print(f"[info] embedding shape: {emb_np.shape} (dim={dim})")

# -------------------- 3) FAISS index --------------------
import faiss
index = faiss.IndexFlatIP(dim)     # inner product (cosine if embeddings are L2-normalized)
index.add(emb_np)
print(f"[info] faiss index: dim={index.d}, ntotal={index.ntotal}")

# -------------------- 4) Generator model --------------------
from transformers import BitsAndBytesConfig

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tok = AutoTokenizer.from_pretrained(model_name)

def load_model():
    # Try 4-bit first, then fall back
    try:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb,
            device_map="auto"
        )
        print("[info] loaded 4-bit quantized model")
        return model
    except Exception as e:
        print("[warn] 4-bit load failed, falling back:", e)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
        return model

model = load_model()
try:
    device = model.device
except AttributeError:
    device = next(model.parameters()).device
print(f"[info] model device: {device}, dtype: {next(model.parameters()).dtype}")

# -------------------- 5) RAG core --------------------
def retrieve(q, k=3):
    qv = to_emb([q])[0].astype("float32")
    D, I = index.search(np.array([qv]), k)
    ctx = "\n".join([docs[i] for i in I[0]])
    return ctx, I[0].tolist()

def chat_generate(q, ctx, max_new_tokens=180, temperature=0.3, do_sample=True):
    prompt = f"""You are a helpful assistant.
Use the CONTEXT to answer the QUESTION briefly.

CONTEXT:
{ctx}

QUESTION: {q}
ANSWER:"""
    ids = tok(prompt, return_tensors="pt").to(device)
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=do_sample, temperature=temperature)
    text = tok.decode(out[0], skip_special_tokens=True)
    return text.split("ANSWER:")[-1].strip()

# -------------------- 6) Single test --------------------
q = "What is MPS?"
ctx, _ = retrieve(q, k=3)
ans = chat_generate(q, ctx)
print("[demo] Q:", q)
print("[demo] A:", ans)

# -------------------- 7) Tiny evaluation --------------------
qa = [
  {"q":"LoRAとは？", "gold_contains":["低ランク","微調整","コスト"]},
  {"q":"RAGとは？", "gold_contains":["外部","検索","知識"]},
  {"q":"FAISSは何？", "gold_contains":["近傍","検索","ベクトル"]},
]

def contains_any(ans, keys):
    return any(k in ans for k in keys)

records, correct = [], 0
for item in qa:
    ctx,_ = retrieve(item["q"], k=3)
    ans = chat_generate(item["q"], ctx)
    ok = contains_any(ans, item["gold_contains"])
    correct += int(ok)
    records.append({"q": item["q"], "ans": ans, "ok": ok, "ctx": ctx})

score = correct/len(qa)
print("accuracy:", round(score, 2))

with open("tiny_rag_v0_1.json","w",encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)
print("[info] saved records to tiny_rag_v0_1.json")
