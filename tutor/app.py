"""Streamlit entry point for the standalone tutor."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from shared.database.sqlite_vocabulary import SQLiteVocabularyStore
from tutor.mocks.rag import MockRag
from tutor.src.agent import Tutor
from tutor.src.gigachat import GigaChat

st.title("Тьютор письменного английского")
state = st.session_state
if "chats" not in state:
    state.chats = {}
    state.next_chat = 1
if "store" not in state:
    state.store = SQLiteVocabularyStore(Path(__file__).with_name("vocabulary.sqlite"))
    state.rag = MockRag(state.store)
limit = st.sidebar.number_input("Карточек за занятие", min_value=1, max_value=30, value=5)
directories = st.sidebar.text_area("Абсолютные пути к папкам заметок, по одному на строку")
paths = [Path(line.strip()).expanduser() for line in directories.splitlines() if line.strip()]
if any(not path.is_absolute() or not path.is_dir() for path in paths):
    st.sidebar.error("Укажите абсолютные пути к существующим папкам.")
else:
    state.rag.directories = tuple(paths)
st.sidebar.caption("Мок RAG использует встроенные примеры.")
if st.sidebar.button("Новый чат") or not state.chats:
    state.chats[state.next_chat] = (Tutor(GigaChat(), state.rag, state.store, limit), [])
    state.chat = state.next_chat
    state.next_chat += 1
chat_id = st.sidebar.selectbox("Чат", list(state.chats), format_func=lambda i: f"Чат {i}", key="chat")
if st.sidebar.button("Удалить чат"):
    del state.chats[chat_id]
    del state["chat"]
    st.rerun()
agent, messages = state.chats[chat_id]
agent.daily_limit = limit
for role, text in messages:
    st.chat_message(role).markdown(text)
if message := st.chat_input("Карточки, перевод или рассуждение?"):
    st.chat_message("user").markdown(message)
    try:
        answer = agent.reply(message).text
    except (OSError, ValueError, RuntimeError, KeyError, IndexError):
        st.error("Не удалось обработать запрос к тьютору. Проверьте настройки и повторите попытку.")
    else:
        messages.extend([("user", message), ("assistant", answer)])
        st.chat_message("assistant").markdown(answer)
