"""
Веб-интерфейс для RAG-системы на базе Gradio.
"""

import gradio as gr
from pathlib import Path
import sys

# Добавляем src в путь
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion import load_chunks
from indexing import EmbeddingIndex, BM25Index
from retrieval import HybridRetriever, Reranker
from generation import RAGGenerator


class RAGApp:
    """
    Веб-приложение для RAG-системы.
    """

    def __init__(self):
        """Инициализация приложения и загрузка индексов."""
        self.chunks = []
        self.embedding_index = None
        self.bm25_index = None
        self.retriever = None
        self.reranker = None
        self.generator = None

        self._load_models()

    def _load_models(self):
        """Загружает предобученные индексы и инициализирует компоненты."""
        # TODO:
        # 1. Загрузить чанки из data/chunks.json
        # 2. Загрузить или построить индексы (embedding + BM25)
        # 3. Инициализировать HybridRetriever
        # 4. Инициализировать Reranker
        # 5. Инициализировать RAGGenerator
        raise NotImplementedError("Реализуйте загрузку моделей")

    def query(self, question: str, use_reranking: bool = True) -> str:
        """
        Обрабатывает вопрос пользователя.

        Args:
            question: вопрос
            use_reranking: использовать ли reranking

        Returns:
            Ответ с источниками в формате Markdown
        """
        # TODO:
        # 1. Поиск (гибридный или только embeddings)
        # 2. Reranking (опционально)
        # 3. Генерация ответа
        # 4. Форматирование ответа с источниками
        raise NotImplementedError("Реализуйте обработку запроса")

    def create_ui(self):
        """Создаёт Gradio-интерфейс."""
        with gr.Blocks(title="RAG Ассистент") as demo:
            gr.Markdown("# RAG Ассистент для поиска по документам")

            with gr.Row():
                with gr.Column(scale=2):
                    question_input = gr.Textbox(
                        label="Ваш вопрос",
                        placeholder="Введите вопрос...",
                        lines=3
                    )
                    use_rerank = gr.Checkbox(label="Использовать reranking", value=True)
                    submit_btn = gr.Button("Задать вопрос", variant="primary")

                with gr.Column(scale=1):
                    status = gr.Textbox(label="Статус", value="Готов к работе", interactive=False)

            answer_output = gr.Markdown(label="Ответ")
            sources_output = gr.JSON(label="Источники")

            def process_query(question, rerank):
                if not question.strip():
                    return "Пожалуйста, введите вопрос", None

                status_val = "Обработка запроса..."
                yield status_val, "", None

                try:
                    answer, sources = self.query(question, use_reranking=rerank)
                    status_val = "Готово"
                    yield status_val, answer, sources
                except Exception as e:
                    status_val = f"Ошибка: {str(e)}"
                    yield status_val, "", None

            submit_btn.click(
                fn=process_query,
                inputs=[question_input, use_rerank],
                outputs=[status, answer_output, sources_output]
            )

        return demo


def main():
    """Запускает веб-приложение."""
    app = RAGApp()
    demo = app.create_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    main()