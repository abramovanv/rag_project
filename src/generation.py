"""
Модуль генерации: вызов LLM для ответа на вопрос с использованием найденных контекстов.

Модель и адрес API — как в Занятии 4 курса:
GigaChat/GigaChat-3-Pro на foundation-models.api.cloud.ru/v1.
"""

import os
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

    def __init__(self, model: str = "GigaChat/GigaChat-3-Pro",
                 api_key: str = None,
                 max_context_length: int = 4000):
        """
        Инициализация генератора.

        Args:
            model: название модели
            api_key: ключ API Cloud.ru (по умолчанию из CLOUD_RU_API_KEY)
            max_context_length: максимальная длина контекста в токенах
        """
        self.model = model
        self.client = OpenAI(
            base_url="https://foundation-models.api.cloud.ru/v1",
            api_key=api_key or os.getenv("CLOUD_RU_API_KEY"),
            timeout=120,
            max_retries=2,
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
        fragments = []
        for i, ctx in enumerate(contexts, start=1):
            page = ctx.get("page_number", "?")
            fragments.append(f"[{i}] (стр. {page}) {ctx.get('text', '')}")

        contexts_block = "\n\n".join(fragments)

        return (
            "Ответь на вопрос на основе следующих фрагментов документа. "
            "Если нужной для ответа информации во фрагментах нет — честно скажи об этом, "
            "не придумывай данные. При ответе ссылайся на номера фрагментов в квадратных "
            "скобках и указывай страницу источника.\n\n"
            f"Фрагменты:\n{contexts_block}\n\n"
            f"Вопрос: {query}\n\n"
            "Ответ:"
        )

    def _truncate_contexts(self, contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Обрезает список контекстов, чтобы уложиться в лимит токенов.

        Оценка примерная: для русского текста 1 токен ≈ 3 символа.
        Контексты обрезаются по порядку; последний чанк может быть урезан
        по длине, лишние — отброшены.

        Args:
            contexts: список контекстов

        Returns:
            Обрезанный список
        """
        budget_chars = self.max_context_length * 3
        result: List[Dict[str, Any]] = []
        used = 0

        for ctx in contexts:
            text = ctx.get("text", "")
            remaining = budget_chars - used
            if remaining <= 0:
                break
            chunk = dict(ctx)
            if len(text) > remaining:
                chunk["text"] = text[:remaining]
            result.append(chunk)
            used += len(chunk["text"])

        return result

    def generate(self, query: str, contexts: List[Dict[str, Any]]) -> GenerationResult:
        """
        Генерирует ответ на вопрос.

        Args:
            query: вопрос пользователя
            contexts: найденные контексты

        Returns:
            Результат генерации с ответом и источниками
        """
        truncated = self._truncate_contexts(contexts)
        prompt = self._build_prompt(query, truncated)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1400,
        )

        answer = response.choices[0].message.content or ""
        tokens_used = response.usage.total_tokens if response.usage else 0

        return GenerationResult(
            answer=answer,
            sources=truncated,
            model=self.model,
            tokens_used=tokens_used,
        )


if __name__ == "__main__":
    print("Модуль генерации. Используйте из main.py")
