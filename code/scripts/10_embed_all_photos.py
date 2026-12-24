"""STEP 10 - Embed every split (train / valid / test) once and save it.

Why: tuning must happen on the VALID split, so the TEST split stays untouched for
the final report. 03_build_photo_index.py only embedded train + test; this adds valid.
It can also embed all splits with another CLIP model, to compare models fairly.

Only missing splits are computed, so it is safe to re-run.

Run:  python scripts/10_embed_all_photos.py                                   # our ViT-B/32 -> adds valid
      python scripts/10_embed_all_photos.py --tag vitl14 --model ViT-L-14     # the senior's model size
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from car_part_retrieval.config import CLIP_MODEL, CLIP_PRETRAINED
from car_part_retrieval.photo_embeddings import SPLITS, embed_paths, has_split, load_clip, save_split, split_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="original")
    ap.add_argument("--model", default=CLIP_MODEL)
    ap.add_argument("--pretrained", default=CLIP_PRETRAINED)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = ap.parse_args()

    todo = [s for s in args.splits if not has_split(args.tag, s)]
    if not todo:
        print(f"All splits already embedded for tag '{args.tag}'. Nothing to do.")
        return
    print(f"Tag '{args.tag}' | model {args.model} ({args.pretrained}) | to embed: {todo}")
    model, preprocess, device = load_clip(args.model, args.pretrained)
    print("Device:", device)

    for split in todo:
        meta = split_meta(split)
        t0 = time.time()
        emb = embed_paths(meta["path"].tolist(), model, preprocess, device,
                          args.batch_size, desc=f"{args.tag}/{split}")
        save_split(args.tag, split, emb, meta,
                   info={"model": args.model, "pretrained": args.pretrained})
        print(f"  {split}: {emb.shape} in {time.time() - t0:.0f}s")
    print("Done.")


if __name__ == "__main__":
    main()
