"""Struktur hasil pencarian dan perhitungan biaya rute."""
from __future__ import annotations

from dataclasses import dataclass, field

from core.grid import Cell, Grid


@dataclass
class SearchResult:
    """Hasil seragam semua algoritma pencarian."""

    algorithm: str
    found: bool
    path: list[Cell]
    cost: int | None
    steps: int
    nodes_expanded: int
    execution_time_ms: float
    explored_order: list[Cell] = field(default_factory=list)
    frontier_peak: int = 0
    heuristic_name: str | None = None
    weight: float = 1.0

    @property
    def label(self) -> str:
        """Nama tampilan, mis. 'A* (Manhattan)' atau 'Weighted A* (Manhattan, w=1.5)'."""
        if self.algorithm == "Weighted A*":
            return f"Weighted A* ({self.heuristic_name}, w={self.weight:g})"
        if self.heuristic_name:
            return f"{self.algorithm} ({self.heuristic_name})"
        return self.algorithm


def path_cost(grid: Grid, path: list[Cell]) -> int:
    """Hitung total biaya rute secara independen dari algoritma.

    Biaya = jumlah biaya setiap sel yang dimasuki (sel awal tidak dihitung).
    Melempar ValueError jika ada langkah tidak bertetangga atau menabrak dinding.
    """
    total = 0
    for prev, cur in zip(path, path[1:]):
        if abs(prev[0] - cur[0]) + abs(prev[1] - cur[1]) != 1:
            raise ValueError(f"Langkah {prev}->{cur} bukan gerakan 4 arah.")
        if not grid.passable(cur):
            raise ValueError(f"Rute menabrak rintangan/keluar batas di {cur}.")
        total += grid.cost(cur)
    return total
