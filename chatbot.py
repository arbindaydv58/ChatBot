import os
import json
from typing import List, Tuple

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder


# =========================
# CONFIG
# =========================
DATA_FILE = "./Data/react_raw.txt"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GROQ_MODEL = "llama-3.3-70b-versatile"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
TOP_K_RETRIEVE = 10
TOP_K_FINAL = 5

EMB_FILE = "embeddings.npz"
CHUNK_FILE = "chunks.json"


# =========================
# LOAD TEXT
# =========================
def load_raw_text(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8") as f:
        return f.read()


# =========================
# CHUNK TEXT
# =========================
def chunk_raw_text(text: str) -> List[str]:

    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(text), step):
        part = text[start:start+CHUNK_SIZE]
        if part:
            chunks.append(part)

    return chunks


# =========================
# BUILD VECTOR INDEX
# =========================
def build_vector_index(chunks, embedder):

    print("Encoding chunks...")

    emb = embedder.encode(
        chunks,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True
    )

    emb_matrix = np.asarray(emb, dtype=np.float32)

    metas = [
        {"chunk_index": i, "source":"react_raw.txt"}
        for i in range(len(chunks))
    ]

    return emb_matrix, metas


# =========================
# SAVE INDEX
# =========================
def save_index(emb_matrix, chunks, metas):

    np.savez(EMB_FILE, emb=emb_matrix)

    data = []
    for c, m in zip(chunks, metas):
        data.append({"text": c, "meta": m})

    with open(CHUNK_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


# =========================
# LOAD INDEX
# =========================
def load_index():

    if not os.path.exists(EMB_FILE):
        return None

    emb = np.load(EMB_FILE)["emb"]

    with open(CHUNK_FILE, encoding="utf-8") as f:
        data = json.load(f)

    chunks = [x["text"] for x in data]
    metas = [x["meta"] for x in data]

    return emb, chunks, metas


# =========================
# RETRIEVE + RERANK
# =========================
def retrieve_and_rerank(
    question,
    chunks,
    emb_matrix,
    metas,
    embedder,
    reranker
):

    query_vec = embedder.encode(
        question,
        normalize_embeddings=True
    ).astype(np.float32)

    sims = emb_matrix @ query_vec
    top_idx = np.argsort(-sims)[:TOP_K_RETRIEVE]

    docs = [chunks[i] for i in top_idx]
    top_metas = [metas[i] for i in top_idx]

    pairs = [(question, d) for d in docs]
    scores = reranker.predict(pairs).tolist()

    ranked = sorted(
        list(zip(docs, top_metas, scores)),
        key=lambda x: x[2],
        reverse=True
    )[:TOP_K_FINAL]

    return ranked


# =========================
# GENERATE
# =========================
def generate_answer(question, ranked, client):

    context = "\n\n---\n\n".join(
        f"[chunk_{m['chunk_index']}]\n{d}"
        for d, m, _ in ranked
    )

    prompt = f"""
You are a React tutor.

Use ONLY the context below.

CONTEXT:
{context}

QUESTION:
{question}

If missing info, say:
"I don't have enough information."
"""

    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature=0.2,
        max_tokens=900
    )

    return resp.choices[0].message.content


# =========================
# MAIN
# =========================
def main():

    load_dotenv()
    api = os.getenv("GROQ_API_KEY")

    if not api:
        raise RuntimeError("Missing GROQ_API_KEY")

    embedder = SentenceTransformer(EMBED_MODEL)
    reranker = CrossEncoder(RERANK_MODEL)
    client = Groq(api_key=api)

    # ----- try loading saved index
    loaded = load_index()

    if loaded:
        emb_matrix, chunks, metas = loaded
        print("Loaded saved index.")
    else:
        print("Building new index...")

        raw = load_raw_text(DATA_FILE)
        chunks = chunk_raw_text(raw)

        emb_matrix, metas = build_vector_index(chunks, embedder)

        save_index(emb_matrix, chunks, metas)
        print("Index saved.")

    print("\nREADY (type exit to quit)\n")

    while True:

        q = input("You: ").strip()

        if q.lower() in {"exit","quit"}:
            break

        ranked = retrieve_and_rerank(
            q, chunks, emb_matrix, metas, embedder, reranker
        )

        answer = generate_answer(q, ranked, client)

        print("\nBot:", answer)


if __name__ == "__main__":
    main()