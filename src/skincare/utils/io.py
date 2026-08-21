from __future__ import annotations
import os
from pathlib import Path
import joblib

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def dump(obj, path: str | Path):
    path = Path(path)
    ensure_dir(path.parent)
    joblib.dump(obj, path)

def load(path: str | Path):
    return joblib.load(path)

def exists(path: str | Path) -> bool:
    return Path(path).exists()
