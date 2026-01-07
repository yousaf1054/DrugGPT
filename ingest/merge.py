import json
from collections import OrderedDict


def merge_and_deduplicate(docs):
    """
    Deduplicate documents using their stable 'id'.
    Keeps the first occurrence.
    """
    unique = OrderedDict()

    for doc in docs:
        doc_id = doc.get("id")
        if not doc_id:
            continue
        if doc_id not in unique:
            unique[doc_id] = doc

    return list(unique.values())


def write_jsonl(docs, output_path):
    """
    Write documents to JSONL file.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
