from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, List, Dict

import pandas as pd


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json(items: Iterable[dict], path: str | Path, indent: int = 2) -> None:
    p = Path(path)
    ensure_parent_dir(p)
    with p.open("w", encoding="utf-8") as f:
        json.dump(list(items), f, indent=indent, ensure_ascii=False)


def read_json(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv_df(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    p = Path(path)
    ensure_parent_dir(p)
    df.to_csv(p, index=index)


def read_csv_df(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)

