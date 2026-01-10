import os
import json
import faiss

_CACHE = {}

def _load_single(path):
    index = faiss.read_index(os.path.join(path, "faiss.index"))
    with open(os.path.join(path, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta

def get_index(root, name):
    if name != "interaction":
        if name not in _CACHE:
            _CACHE[name] = _load_single(os.path.join(root, name))
        return _CACHE[name]

    return [
        d for d in os.listdir(root)
        if d.startswith("interaction_part_")
    ]

def load_interaction_shard(root, shard):
    key = f"interaction::{shard}"
    if key not in _CACHE:
        _CACHE[key] = _load_single(os.path.join(root, shard))
    return _CACHE[key]