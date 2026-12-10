"""Streamlit application and component setup."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from contracts import TutorAgent
from database.sqlite_vocabulary import SQLiteVocabularyStore
from tutor.mocks.rag import MockRag
from tutor.src.agent import Tutor
from tutor.src.gigachat import GigaChat

logger = logging.getLogger(__name__)

st.title("Тьютор письменного английского")
state = st.session_state
if "chats" not in state:
    state.chats = {}
    state.next_chat = 1
if "store" not in state:
    state.store = SQLiteVocabularyStore(Path(__file__).resolve().parents[1] / "database" / "vocabulary.sqlite")
    state.rag = MockRag(state.store)
limit = st.sidebar.number_input("Карточек в день", min_value=1, max_value=30, value=5)
directories = st.sidebar.text_area("Абсолютные пути к папкам заметок, по одному на строку")
paths = [Path(line.strip()).expanduser() for line in directories.splitlines() if line.strip()]
if any(not path.is_absolute() or not path.is_dir() for path in paths):
    st.sidebar.error("Укажите абсолютные пути к существующим папкам.")
st.sidebar.caption("RAG работает на встроенных примерах. Выбранные папки будут использоваться после подключения агента.")
if st.sidebar.button("Новый чат") or not state.chats:
    state.chats[state.next_chat] = (Tutor(GigaChat(), state.rag, state.store, limit), [])
    state.chat = state.next_chat
    state.next_chat += 1
chat_id = st.sidebar.selectbox("Чат", list(state.chats), format_func=lambda i: f"Чат {i}", key="chat")
if st.sidebar.button("Удалить чат"):
    del state.chats[chat_id]
    del state["chat"]
    st.rerun()
agent: TutorAgent
agent, messages = state.chats[chat_id]
for role, text in messages:
    st.chat_message(role).markdown(text)
if message := st.chat_input("Карточки, перевод или рассуждение?"):
    st.chat_message("user").markdown(message)
    try:
        answer = agent.reply(message, daily_limit=limit).text
    except (OSError, ValueError, RuntimeError, KeyError, IndexError):
        logger.exception("Ошибка при обработке запроса к тьютору")
        st.error("Не удалось обработать запрос к тьютору. Проверьте настройки и повторите попытку.")
    else:
        messages.extend([("user", message), ("assistant", answer)])
        st.chat_message("assistant").markdown(answer)
