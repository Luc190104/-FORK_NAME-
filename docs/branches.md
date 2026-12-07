# Работа с ветками

Команды выполняются из корня репозитория. В примерах используется ветка RAG `rag-agent` и каталог `rag/`.

## 1. Создай свою ветку

```bash
git switch main
git pull --ff-only origin main
git switch -c rag-agent
```

## 2. Сделай коммит и отправь ветку на GitHub

```bash
git status
git add rag/
git diff --cached
git commit -m "Add RAG agent"
git push -u origin rag-agent
```

При следующих коммитах в этой ветке достаточно `git push`.

## 3. Открой PR в main

На GitHub выбери **New pull request**, укажи **base** `main` и **compare** `rag-agent`. После ревью выбери **Create a merge commit** и сохрани ветку, если продолжишь в ней работу.

## 4. Подтяни обновления из main в рабочую ветку

Сначала закоммить текущие правки. Затем выполни:

```bash
git switch rag-agent
git pull --no-rebase origin main
git push
```

Команда подтянет изменения из удалённой `main` в текущую рабочую ветку. Если возникнут конфликты, исправь файлы, добавь их через `git add` и заверши слияние командой `git merge --continue` перед `git push`.
