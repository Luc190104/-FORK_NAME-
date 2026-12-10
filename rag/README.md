# Модуль RAG (`rag/`)

Агент RAG отвечает за безопасное сканирование локальных заметок (PKM), извлечение тем и предложений, а также пополнение общей базы лексики `SQLiteVocabularyStore` с помощью модели **GigaChat-2**.

## Структура модуля

* `rag/src/` — ядро `RAGAgent`, клиент `GigaChat-2`, `DirectoryGuard`, маршрутизатор запросов (`router.py`).
* `rag/mocks/` — `MockRAGAgent` для изолированного тестирования без вызовов API.
* `rag/datasets/` — генератор синтетической ПКМ (30 файлов по ~200 слов) и `eval_dataset.json`.
* `rag/evaluation/` — расчёт метрик качества и экспорт агрегированных результатов в CSV.
* `rag/tests/` — модульные и интеграционные тесты (`pytest`).

## Формулы метрик

* **Точность определения типа запроса (`request_type_accuracy`):** `N_correct_type / N_total`
* **Корректность перевода и контекста (`translation_context_accuracy`):** `N_valid_pairs / N_added`
* **Среднее время выполнения по типу запроса и общее:** `sum(t_i) / N`
* **Потребление токенов (`estimated_tokens`):** суммарный расход токенов за прогон оценки.

## Команды запуска

### 1. Генерация синтетической ПКМ (30 файлов по ~200 слов)
```bash
PYTHONPATH=. python -m rag.datasets.generate_synthetic_pkm
```

### 2. Запуск автотестов (`pytest`)
```bash
PYTHONPATH=. pytest -v rag/tests/
```

### 3. Запуск оценки метрик RAG (CSV в `rag/evaluation/results/`)
С реальным API **GigaChat-2**:
```bash
PYTHONPATH=. python -m rag.evaluation.evaluate_rag
```

В оффлайн-режиме на моке:
```bash
PYTHONPATH=. python -m rag.evaluation.evaluate_rag --mock
```

### 4. Запуск всей системы (интерфейс Streamlit)
```bash
PYTHONPATH=. streamlit run tutor/app.py
```
