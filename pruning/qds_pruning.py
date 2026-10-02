import json
from pathlib import Path
import numpy as np


def documents_to_keep(pruning_level=0.30, indices_dir="indices_msmarco_all-MiniLM-L6-v2"):
    budget = round(1 - pruning_level, 2)          # QDS ragiona in quota TENUTA
    indices_dir = Path(indices_dir)
    with open(indices_dir / "corpus_ids.json") as f:
        corpus_ids = json.load(f)
    sel = np.load(indices_dir / f"sel_learned_grpo_b{budget}.npy")
    return [corpus_ids[i] for i in sel]