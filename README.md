# Local Embed and Search

A pipeline for semantic search over PDF documents using ModernBERT embeddings and DuckDB.

## Pipeline Steps

### 0. PDF to Text (Optional)
Convert PDFs to searchable text files. If your corpus is already in `.txt`, `.md`, or `.markdown` format, you can skip this step and proceed directly to Step 1.


```bash
python 0_pdf_to_text.py --input-dir /path/to/pdfs --output-dir /path/to/texts
```

### 1. Prepare Corpus
Extract sentences from text files (including `.txt`, `.md`, and `.markdown`) into a structured corpus.

```bash
python 1_prepare_corpus.py --input-dir /path/to/texts --output corpus.parquet
```

### 2. Generate Embeddings
Embed sentences using ModernBERT. For large corpora, process in chunks.

```bash
# Full corpus
python 2_embed_corpus.py --corpus corpus.parquet --output-dir embeddings

# Chunked (for large corpora)
python 2_embed_corpus.py --corpus corpus.parquet --output-dir embeddings --start-row 0 --end-row 1000000
python 2_embed_corpus.py --corpus corpus.parquet --output-dir embeddings --start-row 1000000 --end-row 2000000
```

### 3. Create Database
Load embeddings into DuckDB.

```bash
python 3_setup_db.py --embeddings-dir embeddings --db-path search.duckdb
```

### 4. Run Search Server
Start the FastAPI search server.

```bash
python 4_search_api.py --db-path search.duckdb --data-dir /path/to/pdfs
```

Visit http://localhost:8000

## Requirements

```
torch
transformers
numpy
pandas
pyarrow
nltk
duckdb
fastapi
uvicorn
tqdm
joblib
textract  # for PDF conversion
```

## Configuration

Environment variables:
- `DB_PATH`: Path to DuckDB database
- `DATA_DIR`: Path to PDF files for serving
- `EMBED_MODEL`: HuggingFace model ID (default: answerdotai/ModernBERT-base)
