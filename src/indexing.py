"""
Модуль индексации: построение эмбеддингов и BM25-индекса для чанков.
"""

import os
import re
import pickle
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

try:
    from openai import OpenAI
    from rank_bm25 import BM25Okapi
    import pymorphy3
except ImportError:
    print("Установите зависимости: pip install openai rank_bm25 pymorphy3")


class EmbeddingIndex:
    """Индекс эмбеддингов для семантического поиска."""

    # К вопросу добавляется retrieval-инструкция (как в Занятии 3 курса);
    # к документам при индексации префикс НЕ добавляется
    QUERY_PREFIX = "Instruct: Given a query, retrieve relevant passages\nQuery: "

    def __init__(self, model: str = "ai-sage/Giga-Embeddings-instruct-3B", api_key: str = None):
        """
        Инициализация индекса эмбеддингов.

        Args:
            model: название модели эмбеддингов
            api_key: ключ API для Cloud.ru (по умолчанию из CLOUD_RU_API_KEY)
        """
        self.model = model
        self.client = OpenAI(
            base_url="https://foundation-models.api.cloud.ru/v1",
            api_key=api_key or os.getenv("CLOUD_RU_API_KEY"),
            timeout=90,
            max_retries=2,
        )
        self.chunks = []
        self.embeddings = None  # матрица нормализованных векторов

    @staticmethod
    def _normalize(matrix) -> np.ndarray:
        """L2-нормализация каждой строки матрицы векторов."""
        arr = np.asarray(matrix, dtype=float)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Строит индекс эмбеддингов батчами по 16 текстов.

        Args:
            chunks: список чанков (словари)
        """
        self.chunks = chunks
        texts = [chunk["text"] for chunk in chunks]
        batch_size = 16
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
            print(f"  Эмбеддинги: {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
        self.embeddings = self._normalize(vectors)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Семантический поиск: косинусная близость вопроса к чанкам.

        Для нормализованных векторов косинусная близость равна
        скалярному произведению, поэтому считаем его напрямую.

        Args:
            query: текст вопроса
            top_k: количество результатов

        Returns:
            Список чанков (словари) с полем score по убыванию близости
        """
        response = self.client.embeddings.create(
            model=self.model, input=[self.QUERY_PREFIX + query]
        )
        q = np.asarray(response.data[0].embedding, dtype=float)
        q = q / np.linalg.norm(q)

        scores = self.embeddings @ q
        order = np.argsort(-scores)[:top_k]

        results = []
        for idx in order:
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(scores[idx])
            results.append(chunk)
        return results

    def save(self, path: Path) -> None:
        """Сохраняет индекс на диск."""
        with open(path, 'wb') as f:
            pickle.dump({"chunks": self.chunks, "embeddings": self.embeddings}, f)

    @classmethod
    def load(cls, path: Path) -> "EmbeddingIndex":
        """Загружает индекс с диска."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            index = cls()
            index.chunks = data["chunks"]
            index.embeddings = data["embeddings"]
            return index


class BM25Index:
    """BM25-индекс для лексического поиска."""

    def __init__(self):
        """Инициализация BM25-индекса."""
        self.chunks = []
        self.index = None
        self.morph = pymorphy3.MorphAnalyzer()

    def _tokenize(self, text: str) -> List[str]:
        """
        Токенизация и лемматизация текста.

        Args:
            text: входной текст

        Returns:
            Список лемм
        """
        words = re.findall(r"[а-яА-ЯёЁa-zA-Z]+", text.lower())
        return [self.morph.parse(word)[0].normal_form for word in words]

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Строит BM25-индекс.

        Args:
            chunks: список чанков
        """
        self.chunks = chunks
        tokenized = [self._tokenize(chunk["text"]) for chunk in chunks]
        self.index = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Лексический поиск.

        Args:
            query: вопрос
            top_k: количество результатов

        Returns:
            Список чанков (словари) с полем score по убыванию BM25
        """
        tokens = self._tokenize(query)
        scores = self.index.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]

        results = []
        for idx in order:
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(scores[idx])
            results.append(chunk)
        return results

    def save(self, path: Path) -> None:
        """Сохраняет индекс на диск."""
        with open(path, 'wb') as f:
            pickle.dump({"chunks": self.chunks, "index": self.index}, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        """Загружает индекс с диска."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            index = cls()
            index.chunks = data["chunks"]
            index.index = data["index"]
            return index


if __name__ == "__main__":
    print("Модуль индексации. Используйте из main.py")