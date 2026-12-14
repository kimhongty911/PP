"""No Match decision for the car-part retrieval pipeline.

Thresholds live in config.yaml:
  no_match_threshold  plain CLIP (v1), chosen by scripts/08_no_match.py (Progress 4)
  adapter_threshold   CLIP + adapter (v2), chosen by scripts/12_compare.py on the valid split
Rule: accept a match if score >= t, otherwise return "No Match".
"""
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def load_config(config_path=CONFIG_PATH):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_threshold(config_path=CONFIG_PATH, key="no_match_threshold"):
    cfg = load_config(config_path)
    if key not in cfg:
        raise KeyError(f"'{key}' not found in {config_path}. "
                       "Run scripts/08_no_match.py (plain CLIP) or scripts/12_compare.py (adapter).")
    return float(cfg[key])


def is_no_match(score, t=None):
    """True if the top-1 similarity is too low to trust (works for a float or a numpy array)."""
    if t is None:
        t = load_threshold()
    return score < t


if __name__ == "__main__":
    t = load_threshold()
    print("threshold t =", t)
    print("is_no_match(0.30) ->", is_no_match(0.30))
    print("is_no_match(0.99) ->", is_no_match(0.99))