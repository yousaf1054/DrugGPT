# index_loader.py

import os
import json
import faiss

_INDEX_CACHE = {}


def _load_index(index_dir):
    index_path = os.path.join(index_dir, "faiss.index")
    meta_path = os.path.join(index_dir, "meta.json")

    index = faiss.read_index(index_path)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return index, meta


def _load_interaction_shards(root_dir):
    shards = {}
    for name in sorted(os.listdir(root_dir)):
        if name.startswith("interaction_part_"):
            shards[name] = _load_index(os.path.join(root_dir, name))
    return shards


def get_index(root_dir, intent):
    if intent in _INDEX_CACHE:
        return _INDEX_CACHE[intent]

    if intent == "interaction":
        _INDEX_CACHE[intent] = _load_interaction_shards(root_dir)
    else:
        _INDEX_CACHE[intent] = _load_index(os.path.join(root_dir, intent))

    return _INDEX_CACHE[intent]
