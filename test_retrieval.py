"""Проверка всего retrieval-пайплайна: BM25 → эмбеддинги → RRF → reranking."""

import sys
from pathlib import Path

sys.path.insert(0, "src")

from indexing import EmbeddingIndex, BM25Index
from retrieval import HybridRetriever, Reranker

QUERY = "Какова чистая прибыль Сбера за 2016 год?"


def show(results, limit=3):
    for r in results[:limit]:
        chunk = r["chunk"] if isinstance(r, dict) and "chunk" in r else r
        score = r["score"] if isinstance(r, dict) and "score" in r else None
        text = chunk["text"][:80].replace(chr(10), " ")
        if score is not None:
            print(f"  {round(score, 4)} | стр. {chunk['page_number']} | {text}")
        else:
            print(f"  стр. {chunk['page_number']} | {text}")


bm25 = BM25Index.load(Path("index/bm25.pkl"))
emb = EmbeddingIndex.load(Path("index/embeddings.pkl"))

print("=== Только BM25 ===")
show(bm25.search(QUERY, top_k=3))

print("=== Только эмбеддинги ===")
show(emb.search(QUERY, top_k=3))

print("=== Гибрид (RRF) ===")
retriever = HybridRetriever(bm25, emb)
results = retriever.search(QUERY, top_k=10)
for i, r in enumerate(results[:5], start=1):
    print(f"  {i}. {round(r.score, 4)} | стр. {r.chunk['page_number']} | {r.chunk['text'][:80].replace(chr(10), ' ')}")

print("=== Reranking (LLM, 1 запрос) ===")
reranker = Reranker()
reranked = reranker.rerank(QUERY, results, top_k=3)
for i, r in enumerate(reranked, start=1):
    print(f"  {i}. {r.score:.0f} | стр. {r.chunk['page_number']} | {r.chunk['text'][:80].replace(chr(10), ' ')}")