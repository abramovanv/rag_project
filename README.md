## Архитектура

```
rag_project/
├── src/
│   ├── ingestion.py      # Извлечение PDF, разбивка на чанки
│   ├── indexing.py       # Построение эмбеддингов и BM25-индекса
│   ├── retrieval.py      # Гибридный поиск (BM25 + embeddings + RRF + reranking)
│   └── generation.py     # Генерация ответа через LLM
├── ui/
│   └── app.py            # Веб-интерфейс на Gradio
├── data/                 # Здесь хранятся чанки (chunks.json)
├── index/                # Здесь хранятся индексы (embeddings.pkl, bm25.pkl)
├── main.py               # CLI для управления системой
├── requirements.txt      # Зависимости
└── README.md            # Этот файл
```

## Установка

```bash
pip install -r requirements.txt
```

## Использование

### 1. Импорт данных

```bash
python main.py ingest путь_к_файлу.pdf
```

Скрипт:
- Извлечёт текст из PDF
- Разобьёт на чанки
- Построит индексы (эмбеддинги + BM25)
- Сохранит в `data/` и `index/`

### 2. Задать вопрос (CLI)

```bash
python main.py query "Ваш вопрос здесь"
```

Вернёт ответ с источниками.

### 3. Веб-интерфейс

```bash
python main.py ui
```

Откроется Gradio-интерфейс на `http://localhost:7860`.

## Компоненты

### Ingestion (`src/ingestion.py`)
- Извлечение текста из PDF через `pypdf` (текстовый слой)
- Разбивка на чанки с сохранением метаданных (страница, источник)
- Сохранение в JSON

### Indexing (`src/indexing.py`)
- **EmbeddingIndex**: семантический поиск через Giga-Embeddings (Cloud.ru API)
- **BM25Index**: лексический поиск через `rank_bm25`

### Retrieval (`src/retrieval.py`)
- **HybridRetriever**: объединение BM25 и embeddings через RRF (Reciprocal Rank Fusion)
- **Reranker**: переранжирование результатов через LLM

### Generation (`src/generation.py`)
- Вызов LLM (DeepSeek через Cloud.ru) для генерации ответа
- Форматирование промпта с контекстами
- Возврат ответа + источников + статистики токенов

## Зависимости

- Python 3.9+
- Доступ к Cloud.ru API (ключ `CLOUD_RU_API_KEY`)
