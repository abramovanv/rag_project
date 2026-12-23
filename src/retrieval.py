"""
Модуль поиска: гибридный поиск (BM25 + эмбеддинги), RRF, reranking.
"""

from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class SearchResult:
    """Результат поиска с оценкой релевантности."""
    chunk: Dict[str, Any]
    score: float
    source: str  # "bm25", "embedding", "reranked"


class HybridRetriever:
    """
    Гибридный поиск: объединение BM25 и семантического поиска через RRF.
    """

    def __init__(self, bm25_index, embedding_index, k: int = 60):
        """
        Инициализация гибридного поискателя.

        Args:
            bm25_index: экземпляр BM25Index
            embedding_index: экземпляр EmbeddingIndex
            k: параметр RRF (обычно 60)
        """
        self.bm25 = bm25_index
        self.embeddings = embedding_index
        self.k = k

    def _reciprocal_rank_fusion(self, bm25_results: List[SearchResult],
                                embedding_results: List[SearchResult]) -> List[SearchResult]:
        """
        Объединение результатов через Reciprocal Rank Fusion.

        Формула: RRF(d) = sum(1 / (k + rank_i(d)))

        Args:
            bm25_results: результаты BM25-поиска
            embedding_results: результаты семантического поиска

        Returns:
            Объединённый список результатов
        """
        # TODO: реализовать RRF
        # 1. Создать словарь chunk_id -> список рангов
        # 2. Для каждого чанка вычислить RRF score
        # 3. Отсортировать по убыванию score
        raise NotImplementedError("Реализуйте RRF")

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """
        Гибридный поиск.

        Args:
            query: вопрос пользователя
            top_k: количество результатов

        Returns:
            Список результатов поиска
        """
        # TODO:
        # 1. Получить результаты из BM25 и embeddings
        # 2. Объединить через RRF
        # 3. Вернуть top_k
        raise NotImplementedError("Реализуйте гибридный поиск")


class Reranker:
    """
    Переранжирование результатов с помощью LLM.
    """

    def __init__(self, model: str = "deepseek-ai/DeepSeek-V4.1-Flash", api_key: str = None):
        """
        Инициализация reranker'а.

        Args:
            model: модель для переранжирования
            api_key: ключ API
        """
        self.model = model
        self.api_key = api_key
        # TODO: инициализировать OpenAI client

    def rerank(self, query: str, candidates: List[SearchResult], top_k: int = 5) -> List[SearchResult]:
        """
        Переранжирует кандидатов с помощью LLM.

        Args:
            query: вопрос
            candidates: список кандидатов (обычно 10-20)
            top_k: количество финальных результатов

        Returns:
            Отранжированный список
        """
        # TODO:
        # 1. Для каждого кандидата составить промпт: "Оцените релевантность фрагмента вопросу"
        # 2. Получить оценку от LLM (0-10 или другое)
        # 3. Отсортировать по оценке
        # 4. Вернуть top_k
        raise NotImplementedError("Реализуйте reranking")


if __name__ == "__main__":
    print("Модуль поиска. Используйте из main.py")