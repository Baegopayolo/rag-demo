import logging
import os

import streamlit as st

from chromaDB_RAG import (
    BASE_URL, LLM_MODEL, FactChatError, KeywordIndex, generate_answer, load_collection,
    load_embedder, retrieve, source_label,
)

st.set_page_config(page_title="한양여대 규정 검색", page_icon="📚", layout="centered")


def setting(name, default=None):
    try:
        return st.secrets.get(name) or os.getenv(name, default)
    except FileNotFoundError:
        return os.getenv(name, default)


@st.cache_resource(show_spinner=False)
def open_index():
    try:
        collection = load_collection()
        load_embedder()
        return collection.count(), None
    except Exception as exc:
        logging.getLogger(__name__).warning("Vector search unavailable (%s)", type(exc).__name__)
        index = KeywordIndex()
        return len(index.rows), index


def render(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("error"):
            st.warning(message["error"])
        docs = message.get("docs", [])
        if docs:
            with st.expander(f"근거 조문 {len(docs)}개", expanded=message.get("show_sources", False)):
                for i, doc in enumerate(docs, 1):
                    st.markdown(f"**[문서 {i}] {source_label(doc)}**")
                    st.write(doc["content"])
                    st.caption(doc["metadata"].get("source_pdf") or doc["metadata"].get("source_file", ""))


st.title("한양여대 규정 검색")
st.write("전문기술석사, 학사학위·비학위 전공심화, 비교과, 주문식, 산업체위탁 교육과정의 규정을 검색합니다.")
with st.spinner("규정 색인을 준비하고 있습니다…"):
    count, keyword_index = open_index()
with st.sidebar:
    st.header("검색 설정")
    k = st.slider("검색할 조문 수", 1, 10, 3)
    st.caption(f"등록 항목 {count:,}개 · " + ("원문 키워드 검색" if keyword_index else "ChromaDB 의미 검색"))
    if keyword_index:
        st.info("의미 검색을 준비할 수 없어 원문 키워드로 검색합니다.")
        if st.button("의미 검색 다시 연결"):
            open_index.clear()
            st.rerun()
    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.rerun()

key = setting("OPENAI_API_KEY")
if not key:
    st.info("원문 검색을 사용할 수 있습니다. FactChat 키를 등록하면 근거를 인용한 답변도 표시됩니다.")
if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    render(message)

question = st.chat_input("예: 전문기술석사과정의 수업연한은 얼마인가요?", max_chars=600)
if question and question.strip():
    question = question.strip()
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    render(user_message)
    try:
        with st.spinner("관련 규정을 검색하고 있습니다…"):
            docs = keyword_index.search(question, k) if keyword_index else retrieve(question, k)
    except Exception as exc:
        logging.getLogger(__name__).warning("Retrieval failed (%s)", type(exc).__name__)
        st.error("색인에서 조문을 읽을 수 없습니다. 잠시 후 다시 시도하세요.")
        st.stop()
    reply = {"role": "assistant", "docs": docs, "content": "관련 조문을 찾았습니다." if docs else
             "제공된 규정에서 관련 조문을 찾지 못했습니다.", "show_sources": True}
    if key and docs:
        try:
            with st.spinner("FactChat이 근거 조문을 확인하고 있습니다…"):
                reply["content"] = generate_answer(question, docs, key, setting("OPENAI_BASE_URL", BASE_URL),
                                                   setting("FACTCHAT_MODEL", LLM_MODEL))
            reply["show_sources"] = False
        except FactChatError as exc:
            reply["error"] = str(exc)
    st.session_state.messages.append(reply)
    render(reply)
