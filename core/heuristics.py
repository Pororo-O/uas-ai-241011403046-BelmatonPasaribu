"""Fungsi heuristik untuk pencarian berinformasi (Greedy, A*, Weighted A*)."""
from __future__ import annotations

import math
from typing import Callable

from core.grid import Cell

Heuristic = Callable[[Cell, Cell], float]


def manhattan(a: Cell, b: Cell) -> float:
    """Jarak Manhattan |dr| + |dc| (admissible untuk gerak 4 arah, biaya >= 1)."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a: Cell, b: Cell) -> float:
    """Jarak Euclidean sqrt(dr^2 + dc^2) (admissible, namun kurang ketat)."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


HEURISTICS: dict[str, Heuristic] = {
    "Manhattan": manhattan,
    "Euclidean": euclidean,
}


def get_heuristic(name: str) -> Heuristic:
    """Ambil fungsi heuristik berdasarkan nama; ValueError jika tidak dikenal."""
    if name not in HEURISTICS:
        raise ValueError(f"Heuristik '{name}' tidak dikenal: {list(HEURISTICS)}")
    return HEURISTICS[name]
