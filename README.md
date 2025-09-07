# CortexQA

CortexQA is an AI-powered PDF question answering system. Upload a PDF, ask a question, and get grounded answers sourced from the document.

## Features
- PDF parsing with `pdfplumber`
- Text chunking with overlap
- Embeddings via `sentence-transformers`
- FAISS vector index for semantic search
- QA via Hugging Face Transformers pipeline
- Streamlit UI

## Tech Stack
- Python, Streamlit
- Sentence-Transformers (embeddings): `all-MiniLM-L6-v2`
- FAISS (similarity search)
- Transformers QA model: `deepset/roberta-base-squad2`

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
Open the URL printed by Streamlit (default: http://localhost:8501). When prompted for email in the terminal, just press Enter to skip.

## Usage
1. Upload a PDF
2. Adjust chunk size, overlap, and top-k in the sidebar (optional)
3. Ask questions and see grounded answers with source chunks

## Troubleshooting
- First run downloads models; allow a few minutes.
- macOS ARM + Python 3.13: versions are pinned for compatibility (faiss-cpu 1.12.0, transformers 4.46.x, tokenizers 0.20.x).
- If port 8501 is busy:
  ```bash
  streamlit run app.py --server.port 8502
  ```
- Clear Streamlit cache if needed:
  ```bash
  streamlit cache clear
  ```

## Roadmap
- Optional OpenAI/Claude providers for embeddings/answers
- Caching vector index across sessions
- Multi-file ingestion and project workspaces
