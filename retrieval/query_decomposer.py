# query_decomposer.py

import re
from typing import List


class QueryDecomposer:
    """
    Splits complex queries into semantic sub-queries.
    """

    def decompose(self, query: str) -> List[str]:
        q = query.lower().strip()
        q = re.sub(r"\s+", " ", q)

        # Force semantic markers
        q = q.replace("what is", "|what is")
        q = q.replace("what are", "|what are")
        q = q.replace("and", "|and")

        parts = [p.strip() for p in q.split("|") if p.strip()]
        return parts
