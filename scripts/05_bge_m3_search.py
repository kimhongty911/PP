"""STEP 5 - BGE-M3 + FAISS: text embeddings and text search over a catalogue.

Catalogue CSV columns: part_number, brand, name, description  (extra columns OK).
Start with data/catalogue/catalogue_template.csv, then replace it with real data.

For each query text the script:
  1. checks for an EXACT part-number match (most reliable), then
  2. runs semantic search with BGE-M3 + FAISS.

Queries come from --query "text" or from the OCR results of step 3.

Run:  python scripts/05_bge_m3_search.py --query "front brake pads"
      python scripts/05_bge_m3_search.py --query "plaquettes de frein avant"
      python scripts/05_bge_m3_search.py --query "EX-OF-20002"
      python scripts/05_bge_m3_search.py            # uses outputs/ocr/ocr_results.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import CATALOGUE, OUTPUTS, TEXT_MODEL, ensure_dirs
from src.utils import normalize_part_number


def catalogue_texts(df):
    cols = [c for c in ("brand", "name", "part_number", "description") if c in df.columns]
    return df[cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()


def exact_match(query, df):
    """Rows whose part number appears in the query text (ignoring spaces/dashes)."""
    q = normalize_part_number(query)
    hits = [i for i, pn in enumerate(df["part_number"].astype(str))
            if len(normalize_part_number(pn)) >= 5 and normalize_part_number(pn) in q]
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogue", default=str(CATALOGUE / "catalogue_template.csv"))
    ap.add_argument("--ocr-csv", default=str(OUTPUTS / "ocr" / "ocr_results.csv"))
    ap.add_argument("--query", action="append", help="query text (can repeat)")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max-queries", type=int, default=10)
    args = ap.parse_args()

    ensure_dirs()
    df = pd.read_csv(args.catalogue).fillna("")
    if "part_number" not in df.columns:
        sys.exit("Catalogue needs a 'part_number' column.")
    print(f"Catalogue: {len(df)} parts from {args.catalogue}")

    # ----- queries -----
    if args.query:
        queries = [(f"query{i + 1}", q) for i, q in enumerate(args.query)]
    elif Path(args.ocr_csv).exists():
        ocr = pd.read_csv(args.ocr_csv).fillna("")
        ocr = ocr[ocr["text_all"] != ""].head(args.max_queries)
        queries = [(Path(r.image).name, r.text_all) for r in ocr.itertuples()]
        if not queries:
            sys.exit("OCR results contain no text. Try --query 'some text' instead.")
    else:
        sys.exit("No --query given and no OCR results found. Run step 3 or use --query.")

    # ----- embed catalogue + build index -----
    print("Loading BGE-M3 (first run downloads ~2 GB)...")
    model = SentenceTransformer(TEXT_MODEL)
    model.max_seq_length = 128
    cat_emb = model.encode(catalogue_texts(df), normalize_embeddings=True,
                           batch_size=16, show_progress_bar=False).astype("float32")
    index = faiss.IndexFlatIP(cat_emb.shape[1])
    index.add(np.ascontiguousarray(cat_emb))

    # ----- search -----
    k = min(args.topk, len(df))
    rows = []
    for name, q in queries:
        q_emb = model.encode([q], normalize_embeddings=True).astype("float32")
        scores, ids = index.search(q_emb, k)
        exact = exact_match(q, df)

        print(f"\n[{name}] \"{q[:80]}\"")
        if exact:
            for i in exact:
                print(f"   EXACT part-number match -> {df.loc[i, 'part_number']} | {df.loc[i, 'name']}")
        for rank, (j, s) in enumerate(zip(ids[0], scores[0]), 1):
            print(f"   {rank}. {df.loc[j, 'part_number']:<14} {df.loc[j, 'name']:<28} score={s:.3f}")
            rows.append({"query_id": name, "query": q, "rank": rank,
                         "part_number": df.loc[j, "part_number"], "name": df.loc[j, "name"],
                         "semantic_score": round(float(s), 4),
                         "exact_match": j in exact})

    out_dir = OUTPUTS / "bge_m3"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "text_search_results.csv", index=False)
    print("\nSaved:", out_dir / "text_search_results.csv")


if __name__ == "__main__":
    main()
