#!/usr/bin/env python3
"""
Step 1: Prepare corpus by extracting sentences from text files.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

import nltk
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

from nltk.tokenize import sent_tokenize


def clean_text(text: str) -> str:
    """Clean extracted text."""
    lines = text.split('\n')
    cleaned = [line.strip() for line in lines if line.strip()]
    text = ' '.join(cleaned)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_sentences(text: str, min_length: int = 20) -> list[str]:
    """Extract sentences from text."""
    sentences = sent_tokenize(text)
    filtered = []
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < min_length:
            continue
        alpha_ratio = sum(c.isalpha() for c in sent) / max(len(sent), 1)
        if alpha_ratio < 0.5:
            continue
        filtered.append(sent)
    return filtered


def process_file(filepath: Path) -> list[dict]:
    """Process a single text file into sentence records."""
    try:
        text = filepath.read_text(encoding='utf-8', errors='ignore')
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return []

    doc_id = filepath.stem
    cleaned = clean_text(text)
    sentences = extract_sentences(cleaned)

    return [
        {'doc_id': doc_id, 'sentence_idx': idx, 'text': sent}
        for idx, sent in enumerate(sentences)
    ]


def main():
    parser = argparse.ArgumentParser(description="Prepare sentence corpus")
    parser.add_argument("--input-dir", required=True, help="Directory with text files")
    parser.add_argument("--output", default="corpus.parquet", help="Output parquet file")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel jobs")

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = []
    for ext in ["txt", "md", "markdown"]:
        files.extend(list(input_dir.glob(f"**/*.{ext}")))

    print(f"Found {len(files)} text files")

    # Process in parallel
    results = Parallel(n_jobs=args.n_jobs)(
        delayed(process_file)(f) for f in tqdm(files, desc="Processing")
    )

    # Flatten and create DataFrame
    records = [r for batch in results for r in batch]
    df = pd.DataFrame(records)
    df['sentence_id'] = range(len(df))
    df = df[['sentence_id', 'doc_id', 'sentence_idx', 'text']]

    print(f"Total sentences: {len(df):,}")
    print(f"Total documents: {df['doc_id'].nunique():,}")

    df.to_parquet(args.output, index=False)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
