# index_loader.py

import os
import json
import faiss

# Cache to avoid reloading indexes repeatedly
_INDEX_CACHE = {}


def _load_index(index_dir):
    index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
    with open(os.path.join(index_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta


def _load_interaction_shards(root_dir):
    shards = {}
    for name in sorted(os.listdir(root_dir)):
        if name.startswith("interaction_part_"):
            shards[name] = _load_index(os.path.join(root_dir, name))
    if not shards:
        raise RuntimeError("No interaction shards found")
    return shards


def get_index(root_dir, intent):
    """
    Lazy-loads and caches indexes by intent.
    Loads ONLY when needed, ONLY once.
    """
    if intent in _INDEX_CACHE:
        return _INDEX_CACHE[intent]

    if intent == "interaction":
        _INDEX_CACHE[intent] = _load_interaction_shards(root_dir)
    else:
        _INDEX_CACHE[intent] = _load_index(os.path.join(root_dir, intent))

    return _INDEX_CACHE[intent]
