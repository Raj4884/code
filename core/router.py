from dataclasses import dataclass
from typing import Literal


@dataclass
class Route:
    kind: Literal["concept", "definition", "numerical", "formula", "mixed"]


def classify_query(query: str) -> Route:
    q = query.lower()
    if any(k in q for k in ["solve", "calculate", "find", "numerical", "question", "mcq"]):
        return Route(kind="numerical")
    if any(k in q for k in ["define", "definition"]):
        return Route(kind="definition")
    if any(k in q for k in ["formula", "derive", "derivation"]):
        return Route(kind="formula")
    if any(k in q for k in ["explain", "concept", "law", "principle"]):
        return Route(kind="concept")
    return Route(kind="mixed")