# Tiny-RAG v0.1 (Colab-friendly)

A tiny end-to-end Retrieval-Augmented Generation (RAG) pipeline you can run in a single notebook or script.

- **Embeddings:** `intfloat/multilingual-e5-small` (SentenceTransformers, L2-normalized)
- **Vector store:** FAISS (IndexFlatIP → cosine similarity)
- **Generator:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0` in 4-bit (`bitsandbytes`) when available
- **Evaluation:** simple keyword-containment accuracy + failure notes

## Why
I often got stuck reading sources line-by-line. With AI assistance I switched to an **Explain → Apply → Read → Teach** loop and first shipped a small working baseline I can improve weekly.

## Quickstart
> Python 3.10+ is recommended. Please install `torch` following the official guide for your environment.

```bash
# Create a virtual environment (optional)
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the demo
python tiny_rag_demo.py
```

> It also runs in Colab (mimic the pip cell at the top of `tiny_rag_demo.py`).

## How it works (TL;DR)
1. Prepare `docs` (10–15 short sentences)  
2. Embed with `SentenceTransformer("intfloat/multilingual-e5-small")` (normalized)  
3. Build FAISS index: `faiss.IndexFlatIP(dim)` → `index.add(emb)`  
4. `retrieve(q, k)` joins top‑k hits as CONTEXT  
5. Generate with TinyLlama (4‑bit if available) via `model.generate`  
6. Evaluate with simple keyword containment and save `records` as JSON

## Evaluation
- `accuracy = correct / len(qa)` (keyword containment)  
- Keep short failure notes (e.g., retrieval miss / vague context / over‑summary)

## Roadmap
- Better chunking (size/overlap), top‑k tuning  
- Re‑ranker (BM25/ColBERT‑lite), hybrid search  
- Metrics: EM/F1/BERTScore + small human eval  
- Optional demo (Gradio/FastAPI) and caching

## Models & Licenses (Please read)
- Generator: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` — **do not commit weights**; they are downloaded at runtime.  
- Embeddings: `intfloat/multilingual-e5-small` — check the model card license on Hugging Face.  
This repository ships **glue code and configs only**. Please respect all upstream licenses and terms.

## Acknowledgments
- Hugging Face `transformers`, `sentence-transformers`  
- FAISS  
- bitsandbytes  
- Community tutorials and AI assistants used for learning

## License
The code in this repo is released under the MIT License (see `LICENSE`).  
**Note:** Model weights are not included. Review each model's license before use.
