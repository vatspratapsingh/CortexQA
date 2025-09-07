import io
import time
import streamlit as st

from cortexqa.pdf_parser import extract_text_from_pdf
from cortexqa.chunking import chunk_text
from cortexqa.embeddings import EmbeddingModel
from cortexqa.index import VectorIndex
from cortexqa.retrieval_qa import RetrievalQA


st.set_page_config(page_title="CortexQA", page_icon="🧠", layout="wide")

st.title("🧠 CortexQA: Ask questions about your PDF")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-k chunks", 1, 10, 5)
    chunk_tokens = st.slider("Chunk size (approx words)", 100, 1000, 500, step=50)
    overlap_tokens = st.slider("Overlap (approx words)", 0, 300, 100, step=25)
    st.markdown("---")
    st.caption("Embeddings: sentence-transformers/all-MiniLM-L6-v2\n\nQA model: deepset/roberta-base-squad2")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"]) 

@st.cache_resource(show_spinner=False)
def get_models():
    emb = EmbeddingModel(model_name="sentence-transformers/all-MiniLM-L6-v2")
    retriever = RetrievalQA(qa_model_name="deepset/roberta-base-squad2")
    return emb, retriever

@st.cache_data(show_spinner=False)
def build_index_from_pdf(file_bytes: bytes, chunk_size: int, overlap: int):
    text = extract_text_from_pdf(io.BytesIO(file_bytes))
    chunks = chunk_text(text, target_chunk_tokens=chunk_size, overlap_tokens=overlap)
    emb_model, _ = get_models()
    index = VectorIndex(embedding_model=emb_model)
    index.build(chunks)
    return index, chunks

if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    with st.spinner("Parsing and indexing PDF..."):
        start = time.time()
        index, chunks = build_index_from_pdf(file_bytes, chunk_tokens, overlap_tokens)
        elapsed = time.time() - start
        st.success(f"Indexed {len(chunks)} chunks in {elapsed:.2f}s")

    query = st.text_input("Ask a question about this document")
    if query:
        with st.spinner("Retrieving and answering..."):
            _, retriever = get_models()
            results = index.search(query, top_k=top_k)
            answer, evidence = retriever.answer(query, results)

            st.subheader("Answer")
            st.write(answer)

            with st.expander("Show sources"):
                for i, ev in enumerate(evidence, start=1):
                    st.markdown(f"**Chunk {i} (score {ev['score']:.3f})**")
                    st.write(ev["text"]) 
