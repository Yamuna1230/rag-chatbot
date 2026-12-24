"""Streamlit interface. Run with: streamlit run app.py"""
import io
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

import evaluate
import rag

load_dotenv()
DATA = Path(__file__).parent / "data" / "college_faq.csv"

st.set_page_config(page_title="Dataset Chatbot", page_icon="🎓")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder():
    return SentenceTransformer(rag.EMBED_MODEL)


@st.cache_resource(show_spinner="Indexing dataset...", max_entries=5)
def get_index(data: bytes, name: str):
    return rag.RAGIndex(rag.load_dataset(io.BytesIO(data), name), get_embedder())


with st.sidebar:
    st.header("Settings")
    upload = st.file_uploader("Use your own dataset (CSV/JSON)", type=["csv", "json"])
    provider = st.selectbox("LLM provider", list(rag.MODELS))
    model = st.selectbox("Model", rag.MODELS[provider])
    k = st.slider("Records to retrieve (top-k)", 1, 8, 4)
    min_score = st.slider("Minimum similarity", 0.0, 0.8, 0.25, 0.05)
    if st.button("Clear chat"):
        st.session_state.messages = []

data, name = (upload.getvalue(), upload.name) if upload else (DATA.read_bytes(), DATA.name)
try:
    index = get_index(data, name)
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()
st.sidebar.caption(f"{name}: {len(index.docs)} records after cleaning")

# A new dataset starts a new conversation
if st.session_state.get("dataset") != (name, hash(data)):
    st.session_state.dataset = (name, hash(data))
    st.session_state.messages = []


def show(message):
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("hits"):
            refused = message["content"] == rag.REFUSAL
            with st.expander("Closest records (none answered it)" if refused else "Sources"):
                for n, h in enumerate(message["hits"], 1):
                    st.markdown(f"**[{n}] Row {h['row'] + 1}** · similarity {h['score']:.2f}")
                    st.text(h["text"])


chat_tab, eval_tab = st.tabs(["Chat", "Evaluation"])

with chat_tab:
    st.title("🎓 Dataset Chatbot")
    st.caption("Answers come only from the loaded dataset.")
    history = st.container()
    with history:
        for m in st.session_state.messages:
            show(m)
    if question := st.chat_input("Ask a question about the dataset"):
        user = {"role": "user", "content": question}
        with history:
            show(user)
        try:
            with st.spinner("Searching and answering..."):
                text, hits = rag.answer(index, question, provider, model, k, min_score)
        except Exception as e:
            st.error(f"LLM request failed: {e}")
        else:
            reply = {"role": "assistant", "content": text, "hits": hits}
            st.session_state.messages += [user, reply]
            with history:
                show(reply)

with eval_tab:
    st.subheader("Retrieval accuracy and answer quality")
    if upload:
        st.info("The test questions are written for the built-in dataset. Remove the upload to run them.")
    else:
        retrieval_only = st.checkbox("Retrieval only (no LLM calls)", value=True)
        if st.button("Run evaluation"):
            with st.spinner("Running test questions..."):
                results = evaluate.run(index, provider, model, k, min_score,
                                       retrieval_only, 0 if retrieval_only else 3.0)
            for line in evaluate.summary(results):
                st.write(line)
            st.dataframe(results, hide_index=True)
            st.download_button("Download CSV", results.to_csv(index=False), "results.csv")
