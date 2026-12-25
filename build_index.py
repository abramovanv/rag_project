"""Построение и сохранение индекса эмбеддингов."""

import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, "src")

from ingestion import load_chunks
from indexing import EmbeddingIndex

Path("index").mkdir(exist_ok=True)

chunks = load_chunks(Path("data/chunks.json"))
print("Чанков:", len(chunks))

index = EmbeddingIndex()
index.build_index([asdict(c) for c in chunks])
index.save(Path("index/embeddings.pkl"))
print("Индекс сохранён. Размерность вектора:", len(index.embeddings[0]))