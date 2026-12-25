"""Проверка семантического поиска по индексу эмбеддингов."""

import sys
from pathlib import Path

sys.path.insert(0, "src")

from indexing import EmbeddingIndex

index = EmbeddingIndex.load(Path("index/embeddings.pkl"))
results = index.search("Какова чистая прибыль Сбера за 2016 год?", top_k=3)
for r in results:
    print(round(r["score"], 4), "| стр.", r["page_number"], "|", r["text"][:100].replace(chr(10), " "))