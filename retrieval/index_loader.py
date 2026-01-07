import os
import json
import faiss


def load_single_index(index_dir):
    """
    Loads one FAISS index + its metadata.
    """
    index_path = os.path.join(index_dir, "faiss.index")
    meta_path = os.path.join(index_dir, "meta.json")

    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing index or metadata in {index_dir}")

    index = faiss.read_index(index_path)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return index, meta


def load_interaction_indices(base_dir):
    """
    Loads all interaction_part_* indices.
    """
    interaction_indices = []

    for name in sorted(os.listdir(base_dir)):
        if not name.startswith("interaction_part_"):
            continue

        part_dir = os.path.join(base_dir, name)
        index, meta = load_single_index(part_dir)
        interaction_indices.append((index, meta))

    if not interaction_indices:
        raise RuntimeError("No interaction indices found")

    return interaction_indices


def load_knowledge_base(index_root):
    """
    Loads ALL knowledge indices into memory.
    """
    KB = {}

    KB["description"] = load_single_index(
        os.path.join(index_root, "description")
    )

    KB["indication"] = load_single_index(
        os.path.join(index_root, "indication")
    )

    KB["side_effect"] = load_single_index(
        os.path.join(index_root, "side_effect")
    )

    KB["food_interaction"] = load_single_index(
        os.path.join(index_root, "food_interaction")
    )

    KB["interaction"] = load_interaction_indices(index_root)

    return KB