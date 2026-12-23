"""
Модуль импорта данных: загрузка PDF, извлечение текста и таблиц, разбивка на чанки.
"""

import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, asdict

try:
    from pypdf import PdfReader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    print("Установите зависимости: pip install pypdf langchain-text-splitters")


@dataclass
class Chunk:
    """Фрагмент текста с метаданными для поиска."""
    id: str
    text: str
    source_file: str
    page_number: int
    chunk_index: int
    metadata: Dict[str, Any]


def extract_pdf_to_chunks(pdf_path: Path, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Chunk]:
    """
    Извлекает текст из PDF через pypdf и разбивает на чанки.

    Текст идёт из текстового слоя PDF; таблицы извлекаются как плоский текст
    (структура колонок не сохраняется).

    Args:
        pdf_path: путь к PDF-файлу
        chunk_size: максимальный размер чанка в символах
        chunk_overlap: перекрытие между чанками

    Returns:
        Список чанков с метаданными
    """
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks: List[Chunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        if page_number % 25 == 0 or page_number == total_pages:
            print(f"  Обработано страниц: {page_number}/{total_pages}", flush=True)

        text = (page.extract_text() or "").strip()
        if not text:
            continue

        for part_number, part in enumerate(splitter.split_text(text)):
            digest = hashlib.sha256(
                f"{pdf_path.name}:{page_number}:{part_number}".encode()
            ).hexdigest()[:12]
            chunks.append(Chunk(
                id=digest,
                text=part,
                source_file=pdf_path.name,
                page_number=page_number,
                chunk_index=len(chunks),
                metadata={"category": "text", "part_number": part_number},
            ))

    return chunks


def save_chunks(chunks: List[Chunk], output_path: Path) -> None:
    """
    Сохраняет чанки в JSON-файл.

    Args:
        chunks: список чанков
        output_path: путь для сохранения JSON
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump([asdict(chunk) for chunk in chunks], f, ensure_ascii=False, indent=2)


def load_chunks(input_path: Path) -> List[Chunk]:
    """
    Загружает чанки из JSON-файла.

    Args:
        input_path: путь к JSON-файлу

    Returns:
        Список чанков
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return [Chunk(**item) for item in data]


if __name__ == "__main__":
    # Пример использования
    pdf_file = Path("../data/sample.pdf")
    if pdf_file.exists():
        chunks = extract_pdf_to_chunks(pdf_file)
        save_chunks(chunks, Path("../data/chunks.json"))
        print(f"Сохранено {len(chunks)} чанков")
    else:
        print(f"Файл {pdf_file} не найден")