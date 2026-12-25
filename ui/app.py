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
        emb_path = Path("index/embeddings.pkl")
        bm25_path = Path("index/bm25.pkl")

        if not emb_path.exists() or not bm25_path.exists():
            raise FileNotFoundError(
                "Индексы не найдены. Запустите: python main.py ingest <pdf>"
            )

        self.embedding_index = EmbeddingIndex.load(emb_path)
        self.bm25_index = BM25Index.load(bm25_path)
        self.retriever = HybridRetriever(self.bm25_index, self.embedding_index)
        self.reranker = Reranker()
        self.generator = RAGGenerator()

    def query(self, question: str, use_reranking: bool = True):
        """
        Обрабатывает вопрос пользователя.

        Args:
            question: вопрос
            use_reranking: использовать ли reranking

        Returns:
            Кортеж (answer_markdown, sources_list)
        """
        results = self.retriever.search(question, top_k=10)

        if use_reranking:
            results = self.reranker.rerank(question, results, top_k=5)
        else:
            results = results[:5]

        contexts = [r.chunk for r in results]
        gen_result = self.generator.generate(question, contexts)

        sources = [
            {
                "file": s.get("source_file", ""),
                "page": s.get("page_number", "?"),
                "text": s.get("text", "")[:200] + "...",
            }
            for s in gen_result.sources
        ]

        return gen_result.answer, sources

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
                    return "Пожалуйста, введите вопрос", "", None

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
