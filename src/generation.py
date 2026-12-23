"""
Модуль генерации: вызов LLM для ответа на вопрос с использованием найденных контекстов.
"""

from typing import List, Dict, Any
from dataclasses import dataclass

try:
    from openai import OpenAI
except ImportError:
    print("Установите зависимости: pip install openai")


@dataclass
class GenerationResult:
    """Результат генерации ответа."""
    answer: str
    sources: List[Dict[str, Any]]  # использованные чанки
    model: str
    tokens_used: int


class RAGGenerator:
    """
    Генератор ответов на основе найденных контекстов (RAG).
    """

    def __init__(self, model: str = "deepseek-ai/DeepSeek-V4.1-Flash",
                 api_key: str = None,
                 max_context_length: int = 4000):
        """
        Инициализация генератора.

        Args:
            model: название модели
            api_key: ключ API Cloud.ru
            max_context_length: максимальная длина контекста в токенах
        """
        self.model = model
        self.client = OpenAI(
            base_url="https://foundation-models-api.cloud.ru/v1",
            api_key=api_key
        )
        self.max_context_length = max_context_length

    def _build_prompt(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """
        Строит промпт для LLM.

        Args:
            query: вопрос пользователя
            contexts: список найденных контекстов

        Returns:
            Готовый промпт
        """
        # TODO: собрать промпт вида:
        # "Ответь на вопрос на основе следующих фрагментов документов.
        #  Если информация не найдена, так и скажи.

        #  Фрагменты:
        #  [1] {text1}
        #  [2] {text2}
        #  ...

        #  Вопрос: {query}

        #  Ответ:"
        raise NotImplementedError("Реализуйте построение промпта")

    def _truncate_contexts(self, contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Обрезает список контекстов, чтобы уложиться в лимит токенов.

        Args:
            contexts: список контекстов

        Returns:
            Обрезанный список
        """
        # TODO: посчитать примерное количество токенов, обрезать по лимиту
        raise NotImplementedError("Реализуйте обрезку контекстов")

    def generate(self, query: str, contexts: List[Dict[str, Any]]) -> GenerationResult:
        """
        Генерирует ответ на вопрос.

        Args:
            query: вопрос пользователя
            contexts: найденные контексты

        Returns:
            Результат генерации с ответом и источниками
        """
        # TODO:
        # 1. Обрезать контексты под лимит
        # 2. Построить промпт
        # 3. Вызвать LLM
        # 4. Вернуть ответ + использованные источники + статистику токенов
        raise NotImplementedError("Реализуйте генерацию")


if __name__ == "__main__":
    print("Модуль генерации. Используйте из main.py")