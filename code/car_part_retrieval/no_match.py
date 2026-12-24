"""The limits for "No Match", each one measured on tuning data. They live in config.yaml:

  adapter_threshold         CLIP + adapter: from here on we are sure ("Looks like"), scripts/12_senior_vs_ours.py
  real_photo_threshold_*    phone photos: from here on "Probably", scripts/24_label_photo_test.py
  text_threshold_real       words, real catalogue (BGE-M3), scripts/20_real_typed_search_test.py
  text_threshold            words, made-up catalogue (BGE-M3), scripts/17_typed_search_test.py
  no_match_threshold        plain CLIP without adapter, scripts/08_no_match_test.py
Rule: a score that reaches the limit may answer. Below it the answer is "No Match".
"""
import json
from pathlib import Path

import yaml

from .config import OUTPUTS

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def load_config(config_path=CONFIG_PATH):
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}


def load_threshold(config_path=CONFIG_PATH, key="no_match_threshold"):
    cfg = load_config(config_path)
    if key not in cfg:
        raise KeyError(f"'{key}' not found in {config_path}. "
                       "Run scripts/08_no_match_test.py (plain CLIP) or scripts/12_senior_vs_ours.py (adapter).")
    return float(cfg[key])


def is_no_match(score, t=None):
    """True if the top-1 similarity is too low to trust (works for a float or a numpy array)."""
    if t is None:
        t = load_threshold()
    return score < t


def thresholds_for(tag):
    """(limit with the adapter, limit without it) of one CLIP model. 'original' (ViT-B/32) is in config.yaml, another
    one (vitl14) in outputs/senior_vs_ours/thresholds.json, written by scripts/12_senior_vs_ours.py."""
    if tag == "original":
        cfg = load_config()
        return cfg.get("adapter_threshold"), cfg.get("no_match_threshold")
    f = OUTPUTS / "senior_vs_ours" / "thresholds.json"
    th = json.loads(f.read_text()) if f.exists() else {}
    return th.get(f"{tag}:CLIP + adapter (v2)"), th.get(f"{tag}:plain CLIP (v1)")


def low_threshold_for(tag):
    """The lower limit for phone photos: from here on the answer is "Probably ..."."""
    return load_config().get(f"real_photo_threshold_{tag}")


def text_threshold_for(catalogue_csv):
    """(limit, config key) for words. The real catalogue has its own limit."""
    key = "text_threshold_real" if Path(catalogue_csv).name.startswith("real_") else "text_threshold"
    return load_config().get(key), key
