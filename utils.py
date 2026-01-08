# utils.py
from collections import Counter
from typing import List

def stable_regime(last_regimes: List[str], votes_needed: int = 2) -> str:
    """
    Returns top regime if it has at least votes_needed occurrences, else "uncertain".
    """
    if not last_regimes:
        return "uncertain"

    c = Counter(last_regimes)
    top, top_count = c.most_common(1)[0]
    return top if top_count >= votes_needed else "uncertain"


def recent_confirm(last_regimes: List[str], target: str, n: int = 2) -> bool:
    """
    True if the last n regimes are all equal to target.
    """
    if len(last_regimes) < n:
        return False
    return all(r == target for r in last_regimes[-n:])

