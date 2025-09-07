# CortexQA

CortexQA is an AI-powered PDF question answering system. Upload a PDF, ask a question, and get grounded answers sourced from the document.

## Features
- PDF parsing with `pdfplumber`
- Text chunking with overlap
- Embeddings via `sentence-transformers`
- FAISS vector index for semantic search
- QA via Hugging Face Transformers pipeline
- Streamlit UI

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

## Notes
- Default models: `sentence-transformers/all-MiniLM-L6-v2` (embeddings), `deepset/roberta-base-squad2` (QA)
- Adjust chunk sizes and top-k in the sidebar.
