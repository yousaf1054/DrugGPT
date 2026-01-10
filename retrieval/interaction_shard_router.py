# interaction_shard_router.py

import hashlib
from typing import List


class InteractionShardRouter:
    """
    Routes interaction queries to a small subset of shards.
    """

    def __init__(self, shard_names: List[str]):
        self.shards = sorted(shard_names)
        self.n = len(self.shards)

    def route(self, drug_name: str, max_shards: int = 2) -> List[str]:
        if not drug_name:
            return self.shards[:1]

        h = int(hashlib.md5(drug_name.encode()).hexdigest(), 16)
        start = h % self.n

        return [
            self.shards[(start + i) % self.n]
            for i in range(min(max_shards, self.n))
        ]
