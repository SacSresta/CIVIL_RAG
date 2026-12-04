# CIVIL_RAG

A research prototype for retrieval-augmented civic research around protest movements and related public-interest topics. It combines PDF ingestion, a local Chroma vector store, retrieval, LLM-generated responses, and a Streamlit interface.

## What the current code does

- The Streamlit entry point is the repository-root `app.py`.
- `civic_rag/backend/rag_pipeline.py` implements the query path used by the app through `rag.answer_query`.
- `civic_rag/backend/ingestion.py` extracts text from PDFs and splits it into chunks with metadata.
- `civic_rag/backend/utils.py` builds and loads the Chroma store.
- `civic_rag/backend/chatmodels.py` contains a separate LangGraph workflow.
- PDFs currently live in `civic_rag/data/`; runtime vector data and the query database are generated locally.

The repository includes sources concerning Nepal, Sri Lanka, and Bangladesh. Review the source documents and their dates before relying on an answer about a particular jurisdiction or event.

## Requirements and setup

Python 3.12 or newer is required by `pyproject.toml`.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Create `civic_rag/.env` with the credentials used by `civic_rag/config.py`:

```env
GROQ_API_KEY=your_groq_api_key
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

Keep real credentials out of Git. The repository's `.gitignore` excludes local environment files.

## Build the local index and run

The included PDFs are under `civic_rag/data/`. To ingest them and build or update the local vector store:

```bash
python update_vector_store.py
```

Then launch the interface from the repository root:

```bash
streamlit run app.py
```

The configured Chroma directory is `civic_rag/chroma_db/`; the query log database is `civic_rag/queries.db`. Both are local runtime data.

For programmatic use of the query function:

```python
from civic_rag.backend.rag_pipeline import answer_query

answer = answer_query("What does the indexed source material say about the topic?")
print(answer)
```

## Important limitations

This is an experimental research assistant. Generated answers can be incomplete, outdated, or unsupported by the retrieved passages. Check citations and source documents directly. It is not legal advice, emergency guidance, or a substitute for qualified local expertise. Do not treat a safety-oriented prompt or model response as a guarantee of safety.

The project currently has no documented automated test suite. Model/API calls require valid credentials and may incur provider charges. Local PDF ingestion downloads or initializes the configured embedding model as needed.
