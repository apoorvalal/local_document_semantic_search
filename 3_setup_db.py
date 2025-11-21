#!/usr/bin/env python3
"""
Step 3: Create DuckDB database with embeddings.
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from tqdm import tqdm


def setup_database(db_path: str):
    """Create database with VSS extension."""
    conn = duckdb.connect(db_path)
    conn.execute("INSTALL vss;")
    conn.execute("LOAD vss;")

    conn.execute("""
        DROP TABLE IF EXISTS sentences;
        CREATE TABLE sentences (
            id INTEGER PRIMARY KEY,
            doc_id VARCHAR NOT NULL,
            sentence_idx INTEGER NOT NULL,
            text VARCHAR NOT NULL,
            embedding FLOAT[768]
        );
    """)
    print(f"Database created: {db_path}")
    return conn


def load_embeddings(conn, embeddings_dir: str, batch_size: int = 10000):
    """Load embeddings from chunk files."""
    emb_dir = Path(embeddings_dir)
    emb_files = sorted(emb_dir.glob("embeddings*.npy"))

    if not emb_files:
        print("No embedding files found!")
        return

    total = 0
    for emb_file in emb_files:
        suffix = emb_file.stem.replace("embeddings", "")
        meta_file = emb_dir / f"metadata{suffix}.parquet"

        if not meta_file.exists():
            print(f"Warning: {meta_file} not found, skipping")
            continue

        print(f"\nLoading: {emb_file.name}")
        embeddings = np.load(emb_file)
        metadata = pd.read_parquet(meta_file)
        print(f"  {len(metadata):,} sentences")

        # Insert in batches
        for i in tqdm(range(0, len(metadata), batch_size), desc="  Inserting"):
            batch_meta = metadata.iloc[i:i + batch_size].copy()
            batch_emb = embeddings[i:i + batch_size]
            batch_meta["embedding"] = [emb.tolist() for emb in batch_emb]

            conn.execute("""
                INSERT INTO sentences
                SELECT sentence_id as id, doc_id, sentence_idx, text, embedding
                FROM batch_meta
            """)

        total += len(metadata)
        del embeddings, metadata

    conn.commit()
    print(f"\nTotal inserted: {total:,}")


def main():
    parser = argparse.ArgumentParser(description="Setup search database")
    parser.add_argument("--db-path", default="search.duckdb", help="Database path")
    parser.add_argument("--embeddings-dir", default="embeddings", help="Embeddings directory")
    parser.add_argument("--skip-load", action="store_true", help="Skip loading")

    args = parser.parse_args()

    conn = setup_database(args.db_path)

    if not args.skip_load:
        load_embeddings(conn, args.embeddings_dir)

    # Verify
    count = conn.execute("SELECT COUNT(*) FROM sentences").fetchone()[0]
    print(f"\nTotal sentences in database: {count:,}")

    conn.close()


if __name__ == "__main__":
    main()
