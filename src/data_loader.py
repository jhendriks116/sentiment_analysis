"""Load the IMDb Large Movie Review dataset.

The dataset ships as individual .txt files. This loader does not merge train+test
and reshuffle. The canonical split exists so results are comparable to the polished
literature.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "aclImdb"

def load_imdb_split(split: str, data_dir: Path = DATA_DIR) -> tuple[list[str], list[str]]:
    #Return (texts, labels) for either 'train' or 'test' split
    if split not in {"train", "test"}:
        raise ValueError(f"Split must be 'train' or 'test. Received: {split}")
    
    texts: list[str] = []
    labels: list[str] = []
    for folder, label in (("pos", "positive"), ("neg", "negative")):
        path = data_dir / split / folder
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Download the IMDb data and extract to {data_dir}. See README for furhter instructions.")
        
        for file in sorted(path.glob("*.txt")):
            if file.name.startswith("._"):
                continue
            texts.append(file.read_text(encoding = "utf-8", errors = "ignore"))
            labels.append(label)

    logger.info("Loaded %d reviews from %s split", len(texts), split)
    return texts, labels