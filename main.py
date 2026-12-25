"""
Главный скрипт для управления RAG-системой.

Использование:
    python main.py ingest <pdf_file>     # Импорт PDF и построение индексов
    python main.py query <question>      # Задать вопрос
    python main.py ui                    # Запустить веб-интерфейс
"""

import sys
from dataclasses import asdict
import os
from pathlib import Path

# Добавляем src в путь
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ingestion import extract_pdf_to_chunks, save_chunks, load_chunks
from indexing import EmbeddingIndex, BM25Index
from retrieval import HybridRetriever, Reranker
from generation import RAGGenerator


def ingest(pdf_path: str):
    """
    Импортирует PDF и строит индексы.

    Args:
        pdf_path: путь к PDF-файлу
    """
    print(f"Обработка {pdf_path}...")

    # 1. Извлечение чанков
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        print(f"Ошибка: файл {pdf_path} не найден")
        return

    chunks = extract_pdf_to_chunks(pdf_file)
    print(f"Извлечено {len(chunks)} чанков")

    # 2. Сохранение чанков
    chunks_path = Path("data/chunks.json")
    save_chunks(chunks, chunks_path)
    print(f"Чанки сохранены в {chunks_path}")

    # 3. Построение индексов
    print("Построение индекса эмбеддингов...")
    emb_index = EmbeddingIndex()
    emb_index.build_index([asdict(c) for c in chunks])
    emb_index.save(Path("index/embeddings.pkl"))
    print("Индекс эмбеддингов сохранён")

    print("Построение BM25-индекса...")
    bm25_index = BM25Index()
    bm25_index.build_index([asdict(c) for c in chunks])
    bm25_index.save(Path("index/bm25.pkl"))
    print("BM25-индекс сохранён")

    print("Импорт завершён!")


def query(question: str):
    """
    Задаёт вопрос RAG-системе.

    Args:
        question: вопрос пользователя
    """
    # Загрузка компонентов
    chunks_path = Path("data/chunks.json")
    if not chunks_path.exists():
        print("Ошибка: индексы не построены. Запустите: python main.py ingest <pdf>")
        return

    emb_index = EmbeddingIndex.load(Path("index/embeddings.pkl"))
    bm25_index = BM25Index.load(Path("index/bm25.pkl"))
    retriever = HybridRetriever(bm25_index, emb_index)
    reranker = Reranker()
    generator = RAGGenerator()

    # Поиск
    print("Поиск релевантных фрагментов...")
    results = retriever.search(question, top_k=10)

    # Reranking
    print("Переранжирование...")
    reranked = reranker.rerank(question, results, top_k=5)

    # Генерация ответа
    print("Генерация ответа...")
    contexts = [r.chunk for r in reranked]
    result = generator.generate(question, contexts)

    # Вывод
    print("\n" + "="*60)
    print("ОТВЕТ:")
    print("="*60)
    print(result.answer)
    print("\n" + "="*60)
    print("ИСТОЧНИКИ:")
    print("="*60)
    for i, source in enumerate(result.sources, 1):
        print(f"\n[{i}] {source['source_file']}, стр. {source['page_number']}")
        print(f"    {source['text'][:200]}...")

    print(f"\nТокенов использовано: {result.tokens_used}")


def main():
    """Точка входа."""
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1]

    if command == "ingest":
        if len(sys.argv) < 3:
            print("Использование: python main.py ingest <pdf_file>")
            return
        ingest(sys.argv[2])

    elif command == "query":
        if len(sys.argv) < 3:
            print("Использование: python main.py query <question>")
            return
        query(" ".join(sys.argv[2:]))

    elif command == "ui":
        print("Запуск веб-интерфейса...")
        os.system("python ui/app.py")

    else:
        print(f"Неизвестная команда: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()