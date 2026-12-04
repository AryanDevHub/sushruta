"""Config loading and repo paths. One frozen seed, read from config.yaml."""
import os
import random
from pathlib import Path

import numpy as np
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"
# The evaluated index lives in index/ and is not committed. The hosted demo needs
# an index inside the repo, so BIOMED_RAG_INDEX_DIR points build_index.py and the
# app at hosted/ when a smaller CPU-sized index is being built or served.
INDEX = ROOT / os.environ.get("BIOMED_RAG_INDEX_DIR", "index")


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def ensure_dirs():
    for d in (ARTIFACTS, DATA, INDEX, ARTIFACTS / "logs"):
        d.mkdir(parents=True, exist_ok=True)
