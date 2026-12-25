"""Проверка BM25-поиска по чанкам. API Cloud.ru не требуется."""

import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, "src")

from ingestion import load_chunks
from indexing import BM25Index

Path("index").mkdir(exist_ok=True)

chunks = load_chunks(Path("data/chunks.json"))
index = BM25Index()
index.build_index([asdict(c) for c in chunks])
index.save(Path("index/bm25.pkl"))
print("BM25-индекс построен:", len(chunks), "чанков")

results = index.search("чистая прибыль 2016", top_k=3)
for r in results:
    print(round(r["score"], 2), "| стр.", r["page_number"], "|", r["text"][:100].replace(chr(10), " "))