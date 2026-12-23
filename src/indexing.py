"""
Модуль индексации: построение эмбеддингов и BM25-индекса для чанков.
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import asdict

try:
    from openai import OpenAI
    from rank_bm25 import BM25Okapi
    import pymorphy3
except ImportError:
    print("Установите зависимости: pip install openai rank_bm25 pymorphy3")


class EmbeddingIndex:
    """Индекс эмбеддингов для семантического поиска."""

    def __init__(self, model: str = "Giga-Embeddings-instruct-3B", api_key: str = None):
        """
        Инициализация индекса эмбеддингов.

        Args:
            model: название модели эмбеддингов
            api_key: ключ API для Cloud.ru
        """
        self.model = model
        self.client = OpenAI(
            base_url="https://foundation-models-api.cloud.ru/v1",
            api_key=api_key or os.getenv("CLOUD_RU_API_KEY")
        )
        self.chunks = []
        self.embeddings = []

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Строит индекс эмбеддингов для списка чанков.

        Args:
            chunks: список чанков (словари)
        """
        self.chunks = chunks
        texts = [chunk["text"] for chunk in chunks]

        # TODO: батчево получить эмбеддинги через API
        # 1. Разбить texts на батчи по 16
        # 2. Для каждого батча вызвать client.embeddings.create()
        # 3. Нормализовать векторы (L2 нормализация)
        # 4. Сохранить в self.embeddings

        raise NotImplementedError("Реализуйте построение индекса эмбеддингов")

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Семантический поиск по вопросу.

        Args:
            query: текст вопроса
            top_k: количество результатов

        Returns:
            Список чанков с оценками релевантности
        """
        # TODO: получить эмбеддинг вопроса, вычислить cosine similarity, вернуть top_k
        raise NotImplementedError("Реализуйте семантический поиск")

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
        # TODO: разбить на слова, убрать пунктуацию, лемматизировать
        raise NotImplementedError("Реализуйте токенизацию")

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
            Список чанков с оценками BM25
        """
        # TODO: токенизировать query, получить scores, вернуть top_k
        raise NotImplementedError("Реализуйте BM25-поиск")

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