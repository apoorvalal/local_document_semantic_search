#!/usr/bin/env python3
"""
Step 4: FastAPI search server with semantic and keyword search.
"""

import argparse
import os
import re
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

# Configuration
DB_PATH = os.getenv("DB_PATH", "search.duckdb")
DATA_DIR = os.getenv("DATA_DIR", "data")
MODEL_ID = os.getenv("EMBED_MODEL", "answerdotai/ModernBERT-base")
TEMPLATE_DIR = Path(__file__).parent / "templates"


class QueryEmbedder:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None

    def load(self):
        if self.model is not None:
            return
        print(f"Loading {self.model_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(
            self.model_id, torch_dtype=torch.bfloat16
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def embed(self, text: str) -> list[float]:
        self.load()
        inputs = self.tokenizer(
            text, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        outputs = self.model(**inputs)
        mask = inputs["attention_mask"]
        token_emb = outputs.last_hidden_state
        mask_expanded = mask.unsqueeze(-1).expand(token_emb.size()).float()
        mean_emb = torch.sum(token_emb * mask_expanded, dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        emb = mean_emb.cpu().float().numpy()[0]
        return (emb / np.linalg.norm(emb)).tolist()


embedder = QueryEmbedder(MODEL_ID)


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedder.load()
    yield


app = FastAPI(title="Semantic Search", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Serve data files if directory exists
if Path(DATA_DIR).exists():
    app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")


# Models
class SentenceResult(BaseModel):
    sentence_id: int
    text: str
    score: float


class DocResult(BaseModel):
    doc_id: str
    file_path: str
    sentences: list[SentenceResult]
    top_score: float
    match_count: int


class SearchResponse(BaseModel):
    query: str
    mode: str
    docs: list[DocResult]
    total_docs: int
    total_sentences: int


def group_results(rows: list) -> list[DocResult]:
    docs = defaultdict(list)
    for row in rows:
        sentence_id, doc_id, text, score = row[0], row[1], row[2], row[3]
        docs[doc_id].append(SentenceResult(sentence_id=sentence_id, text=text, score=float(score)))

    results = []
    for doc_id, sentences in docs.items():
        results.append(DocResult(
            doc_id=doc_id,
            file_path=f"data/{doc_id}.pdf",
            sentences=sentences,
            top_score=max(s.score for s in sentences),
            match_count=len(sentences),
        ))
    results.sort(key=lambda x: x.top_score, reverse=True)
    return results


def get_db():
    conn = duckdb.connect(DB_PATH, read_only=True)
    conn.execute("LOAD vss;")
    return conn


@app.get("/search/semantic", response_model=SearchResponse)
async def semantic_search(
    q: str = Query(...),
    limit: int = Query(50, ge=1, le=500),
):
    if not q.strip():
        raise HTTPException(400, "Query cannot be empty")

    embedding = embedder.embed(q)
    conn = get_db()
    try:
        result = conn.execute("""
            SELECT id, doc_id, text, array_cosine_similarity(embedding, ?::FLOAT[768]) as score
            FROM sentences ORDER BY score DESC LIMIT ?
        """, [embedding, limit]).fetchall()
    finally:
        conn.close()

    docs = group_results(result)
    return SearchResponse(
        query=q, mode="semantic", docs=docs,
        total_docs=len(docs), total_sentences=sum(d.match_count for d in docs)
    )


@app.get("/search/keyword", response_model=SearchResponse)
async def keyword_search(
    q: str = Query(...),
    limit: int = Query(50, ge=1, le=500),
):
    if not q.strip():
        raise HTTPException(400, "Query cannot be empty")

    try:
        re.compile(q, re.IGNORECASE)
    except re.error as e:
        raise HTTPException(400, f"Invalid regex: {e}")

    conn = get_db()
    try:
        result = conn.execute("""
            SELECT id, doc_id, text, 1.0 as score
            FROM sentences WHERE regexp_matches(text, ?, 'i') LIMIT ?
        """, [q, limit]).fetchall()
    finally:
        conn.close()

    docs = group_results(result)
    return SearchResponse(
        query=q, mode="keyword", docs=docs,
        total_docs=len(docs), total_sentences=sum(d.match_count for d in docs)
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_ID}


@app.get("/", response_class=HTMLResponse)
async def index():
    return (TEMPLATE_DIR / "index.html").read_text()


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=DB_PATH)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    DB_PATH = args.db_path
    DATA_DIR = args.data_dir

    uvicorn.run(app, host="0.0.0.0", port=args.port)
