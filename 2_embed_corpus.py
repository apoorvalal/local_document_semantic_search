#!/usr/bin/env python3
"""
Step 2: Generate embeddings for sentence corpus.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


class SentenceEmbedder:
    def __init__(self, model_id: str, batch_size: int = 64, max_length: int = 256):
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None

    def load_model(self):
        if self.model is not None:
            return
        print(f"Loading {self.model_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(
            self.model_id, torch_dtype=torch.bfloat16
        ).to(self.device)
        self.model.eval()
        print(f"Model loaded on {self.device}")

    @torch.no_grad()
    def embed(self, texts: list[str]) -> np.ndarray:
        self.load_model()
        all_embeddings = []

        for i in tqdm(range(0, len(texts), self.batch_size), desc="Embedding"):
            batch = texts[i:i + self.batch_size]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt"
            ).to(self.device)

            outputs = self.model(**inputs)
            mask = inputs["attention_mask"]
            token_emb = outputs.last_hidden_state
            mask_expanded = mask.unsqueeze(-1).expand(token_emb.size()).float()
            sum_emb = torch.sum(token_emb * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            mean_emb = sum_emb / sum_mask
            all_embeddings.append(mean_emb.cpu().float().numpy())

        embeddings = np.vstack(all_embeddings)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.clip(norms, 1e-9, None)


def main():
    parser = argparse.ArgumentParser(description="Embed sentence corpus")
    parser.add_argument("--corpus", default="corpus.parquet", help="Corpus file")
    parser.add_argument("--output-dir", default="embeddings", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--model", default="answerdotai/ModernBERT-base", help="Model ID")
    parser.add_argument("--start-row", type=int, help="Start row (for chunking)")
    parser.add_argument("--end-row", type=int, help="End row (for chunking)")

    args = parser.parse_args()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load corpus
    df = pd.read_parquet(args.corpus)

    # Apply row slicing
    if args.start_row is not None or args.end_row is not None:
        start = args.start_row or 0
        end = args.end_row or len(df)
        df = df.iloc[start:end]
        suffix = f"_{start}_{end}"
        print(f"Loaded {len(df):,} sentences (rows {start:,} to {end:,})")
    else:
        suffix = ""
        print(f"Loaded {len(df):,} sentences")

    # Embed
    embedder = SentenceEmbedder(args.model, args.batch_size)
    embeddings = embedder.embed(df["text"].tolist())

    # Save
    np.save(output_path / f"embeddings{suffix}.npy", embeddings)
    df.to_parquet(output_path / f"metadata{suffix}.parquet", index=False)

    config = {
        "n_sentences": len(df),
        "embedding_dim": embeddings.shape[1],
        "model_id": args.model,
        "start_row": args.start_row,
        "end_row": args.end_row,
    }
    with open(output_path / f"config{suffix}.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"Saved embeddings: {embeddings.shape}")


if __name__ == "__main__":
    main()
