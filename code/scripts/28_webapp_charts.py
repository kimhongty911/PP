"""Step 28: numbers for the charts of the web app, taken from the result files of the study.

    python scripts/28_demo_website_data.py

Reads outputs/ (steps 07, 12, 24, 29 and the check of the web app) and writes webapp/frontend/public/data/results.json, so no number is typed by hand.
All shares are in percent.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from car_part_retrieval.config import OUTPUTS  # noqa: E402
from car_part_retrieval.no_match import load_config  # noqa: E402
from car_part_retrieval.photo_embeddings import load_split  # noqa: E402

TARGET = ROOT / "webapp" / "frontend" / "public" / "data" / "results.json"
NEAR_COPY = 0.9494                          # from here on a test photo counts as a copy (step 07)
BASELINE, OURS = "senior rules (warn < 0.35)", "CLIP + adapter (v2)"


def percent(x):
    return round(100 * float(x), 1)


def bar(right, wrong, false_answers, number=0.0):
    return {"number": percent(number), "right": percent(right), "wrong": percent(wrong),
            "none": percent(abs(1 - number - right - wrong)), "false_answers": percent(false_answers)}


def near_copies():
    """Similarity of each test photo to the nearest training photo of the same type (plain CLIP, as in step 07)."""
    train, train_type, _ = load_split("original", "train")
    test, test_type, _ = load_split("original", "test")
    same = np.asarray(train_type)[None] == np.asarray(test_type)[:, None]
    best = np.where(same, test @ train.T, -1).max(1)
    edges = np.concatenate([np.arange(NEAR_COPY, 0.66, -0.0125)[::-1], [0.962, 0.9746, 0.9872, 1.0]])
    counts, _ = np.histogram(np.minimum(best, 1.0), edges)
    bins = [{"from": round(a, 4), "to": round(b, 4), "photos": int(n), "copy": bool(a >= NEAR_COPY - 1e-6)}
            for a, b, n in zip(edges, edges[1:], counts, strict=False)]
    first = next(i for i, b in enumerate(bins) if b["photos"])
    return {"line": NEAR_COPY, "photos": len(best), "copies": int((best >= NEAR_COPY).sum()), "bins": bins[first:]}


def limit_curve():
    t = pd.read_csv(OUTPUTS / "label_photos" / "limit.csv")
    t = t[t.model == "vitl14"].copy()
    t["limit"] = pd.to_numeric(t.limit, errors="coerce")           # two rows have a name instead of a number
    t = t[t.limit.between(0.4, 0.95)].sort_values("limit")
    return [{"limit": round(r["limit"], 3), "right": percent(r["right type"]), "wrong": percent(r["wrong"]),
             "none": percent(r["no match"]), "false_answers": percent(r["FAR"])} for _, r in t.iterrows()]


def before_and_after():
    clean = pd.read_csv(OUTPUTS / "senior_vs_ours" / "summary.csv")
    clean = clean[clean.model == "ViT-L-14-quickgelu"].set_index("system")
    phone = pd.read_csv(OUTPUTS / "photo_workflow" / "test.csv")
    phone = phone[phone.system.str.contains("complete workflow")].set_index("group")
    old_phone = pd.read_csv(OUTPUTS / "label_photos" / "baseline.csv").set_index("photos")
    old, new, now = clean.loc[BASELINE], clean.loc[OURS], phone.loc["all photos"]
    readable = phone.loc["the own number can be read"]
    return {
        "clean": {"photos": 185, "first_before": percent(old["R@1"]), "first_after": percent(new["R@1"]),
                  "before": bar(old.correct_answers_known, old.wrong_answers_known, old.FAR),
                  "after": bar(new.correct_answers_known, new.wrong_answers_known, new.FAR)},
        "phone": {"photos": int(now.photos),
                  "before": bar(old_phone.loc["all photos", "right type (always answers)"],
                                old_phone.loc["all photos", "wrong"], 1.0),
                  "after": bar(now["right type"], now["wrong"], now["false answers (FAR)"], now["right number"])},
        "readable_number": {"photos": int(readable.photos), "before": old_pattern_share(),
                            "after": percent(readable["right number"])}}


def workflow():
    """What the new steps bring (step 29): street photos with and without YOLOv8, and the order of the parts."""
    street = pd.read_csv(OUTPUTS / "photo_workflow" / "street.csv")
    street = street[street["photo of"] == "a part of the shop"].set_index("system")
    test = pd.read_csv(OUTPUTS / "photo_workflow" / "test.csv")
    label = test[test.group == "a label is in the photo"].set_index("system")["exact_part_shown"]
    return {"street": {"photos": int(street.photos.iloc[0]), "before": int(street.right["whole photo"]),
                       "after": int(street.right.drop("whole photo").iloc[0])},
            "label": {"photos": int(test[test.group == "a label is in the photo"].photos.iloc[0]),
                      "before": percent(label[label.index.str.startswith("whole photo")].iloc[0]),
                      "after": percent(label[label.index.str.contains("complete workflow")].iloc[0])}}


def live_test():
    """The web app itself on all clean test photos (npm run check -- 185), to compare with a test on the page "Test"."""
    verdict = pd.read_csv(OUTPUTS / "live_test" / "all_test_photos.csv").verdict
    share = verdict.value_counts(normalize=True)
    return {"photos": len(verdict), **{name: percent(share.get(name, 0)) for name in ("right", "wrong", "none")}}


def old_pattern_share():
    """Step 24 writes this one number only into its log."""
    log = (OUTPUTS / "label_photos" / "baseline.log").read_text(encoding="utf-8")
    return float(re.search(r"([\d.]+)% of the 43 where a person can read it", log)[1])


if __name__ == "__main__":
    strict = json.loads((OUTPUTS / "senior_vs_ours" / "thresholds.json").read_text())["vitl14:CLIP + adapter (v2)"]
    result = {"limits": {"lower": load_config()["real_photo_threshold_vitl14"], "strict": strict},
              "near_copies": near_copies(), "limit_curve": limit_curve(), "before_and_after": before_and_after(),
              "workflow": workflow(), "live_test": live_test()}
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(result["before_and_after"], indent=1))
    print("near copies:", result["near_copies"]["copies"], "of", result["near_copies"]["photos"],
          "| points of the curve:", len(result["limit_curve"]), "->", TARGET.relative_to(ROOT))
