# retrieval/interaction_shard_router.py

import hashlib


class InteractionShardRouter:
    def __init__(self, shard_names, fanout=2):
        self.shard_names = sorted(shard_names)
        self.n = len(self.shard_names)
        self.fanout = fanout

    def route(self, key: str):
        h = int(hashlib.md5(key.encode()).hexdigest(), 16)
        start = h % self.n
        return [
            self.shard_names[(start + i) % self.n]
            for i in range(self.fanout)
        ]
