# DocuMind AI — RAG Document Assistant

<https://documind-rag-demo-8wvrba8q3zhs3ipqhxetu5.streamlit.app/>

**Live Demo:** [Launch DocuMind AI](https://documind-rag-demo-8wvrba8q3zhs3ipqhxetu5.streamlit.app/)

A public-facing Retrieval-Augmented Generation demo built with Streamlit and Google's Gemini API. Upload PDF, DOCX, TXT or Markdown files, create a semantic index, ask questions, and inspect retrieved source chunks behind each answer.

## Features

- PDF, DOCX, TXT and Markdown ingestion
- Paragraph-aware chunking with overlap
- Gemini embeddings (`gemini-embedding-001`)
- In-memory vector index with normalized cosine similarity
- Top-k semantic retrieval and grounded Gemini 3.5 Flash-Lite answers
- Source citations and multi-turn chat
- Bundled fictional employee handbook for instant testing
- API key stored in Streamlit secrets/environment, never in source code

## Architecture

```text
Documents -> Text extraction -> Chunking -> Gemini embeddings -> Vector index
Question -> Query embedding -> Cosine similarity -> Top-k context -> Gemini answer + citations
```

## Run locally

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY="YOUR_GOOGLE_AI_STUDIO_KEY"
streamlit run app.py
```

Alternatively, add `GOOGLE_API_KEY = "YOUR_KEY"` to `.streamlit/secrets.toml`.

## Deploy

1. Open https://share.streamlit.io/ and connect GitHub.
2. Create an app from this repository, branch `main`, entrypoint `app.py`.
3. Add this under Advanced settings → Secrets:

```toml
GOOGLE_API_KEY = "YOUR_GOOGLE_AI_STUDIO_KEY"
```

4. Deploy.

## Safety and limitations

- Never commit your API key. Use Streamlit secrets.
- This is a portfolio demo, not a multi-tenant production service. Documents and embeddings stay in the active Streamlit session and are not persisted.
- Public visitors can consume your Gemini quota. Basic per-session limits are not robust abuse prevention. Monitor API usage; for commercial deployment add authentication, server-side rate limiting, tenant isolation, durable storage, observability and deletion controls.
- Scanned PDFs require OCR before upload.
- Do not upload confidential documents.

## Upwork portfolio summary

Built an end-to-end RAG application for document-grounded question answering. Implemented document parsing, paragraph-aware chunking, Gemini embeddings, semantic retrieval, context assembly, multi-turn QA and source transparency.

**Tech:** Python, Streamlit, Google Gemini API, embeddings, RAG, NumPy, PyPDF, python-docx.
