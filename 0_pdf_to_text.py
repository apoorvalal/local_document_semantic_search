#!/usr/bin/env python3
"""
Step 0: Convert PDFs to text files.
"""

import argparse
from pathlib import Path

import textract
from joblib import Parallel, delayed
from tqdm import tqdm


def convert_pdf(pdf_path: Path, output_dir: Path) -> bool:
    """Convert a single PDF to text."""
    try:
        text = textract.process(str(pdf_path), method='pdftotext')
        output_path = output_dir / f"{pdf_path.stem}.txt"
        output_path.write_bytes(text)
        return True
    except Exception as e:
        print(f"Error converting {pdf_path}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Convert PDFs to text")
    parser.add_argument("--input-dir", required=True, help="Directory containing PDFs")
    parser.add_argument("--output-dir", required=True, help="Output directory for text files")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel jobs (-1 for all cores)")

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all PDFs
    pdfs = list(input_dir.glob("**/*.pdf"))
    print(f"Found {len(pdfs)} PDFs")

    # Convert in parallel
    results = Parallel(n_jobs=args.n_jobs)(
        delayed(convert_pdf)(pdf, output_dir) for pdf in tqdm(pdfs, desc="Converting")
    )

    success = sum(results)
    print(f"Converted {success}/{len(pdfs)} PDFs")


if __name__ == "__main__":
    main()
