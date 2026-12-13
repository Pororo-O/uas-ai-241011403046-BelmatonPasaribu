"""Algoritma Intelligent Search: BFS, UCS, Greedy, A*, dan Weighted A*.

Semua algoritma mengembalikan `SearchResult` yang seragam. Uji tujuan dilakukan
saat node di-ekspansi (di-pop), sehingga `nodes_expanded` konsisten antar algoritma.
"""
from __future__ import annotations

import heapq
import itertools
from collections import deque
from time import perf_counter

from core.grid import Cell, Grid
from core.heuristics import get_heuristic
from core.metrics import SearchResult, path_cost

ALGORITHM_NAMES: list[str] = ["BFS", "UCS", "Greedy", "A*", "Weighted A*"]


def _reconstruct_path(parent: dict[Cell, Cell | None], goal: Cell) -> list[Cell]:
    """Susun rute dari start ke goal dengan menelusuri pointer parent."""
    path: list[Cell] = []
    node: Cell | None = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


def _build_result(
    grid: Grid,
    algorithm: str,
    found: bool,
    parent: dict[Cell, Cell | None],
    explored: list[Cell],
    frontier_peak: int,
    t0: float,
    heuristic_name: str | None = None,
    weight: float = 1.0,
) -> SearchResult:
    """Bungkus hasil pencarian menjadi SearchResult (biaya dihitung via path_cost)."""
    path = _reconstruct_path(parent, grid.goal) if found else []
    cost = path_cost(grid, path) if found else None
    elapsed_ms = (perf_counter() - t0) * 1000.0
    return SearchResult(
        algorithm=algorithm,
        found=found,
        path=path,
        cost=cost,
        steps=max(len(path) - 1, 0),
        nodes_expanded=len(explored),
        execution_time_ms=elapsed_ms,
        explored_order=explored,
        frontier_peak=frontier_peak,
        heuristic_name=heuristic_name,
        weight=weight,
    )


def bfs(grid: Grid) -> SearchResult:
    """Breadth-First Search: antrean FIFO; minimal langkah, abai biaya sel."""
    t0 = perf_counter()
    start, goal = grid.start, grid.goal
    queue: deque[Cell] = deque([start])
    parent: dict[Cell, Cell | None] = {start: None}
    explored: list[Cell] = []
    peak = 1
    found = False
    while queue:
        cur = queue.popleft()
        explored.append(cur)
        if cur == goal:
            found = True
            break
        for nb in grid.neighbors(cur):
            if nb not in parent:
                parent[nb] = cur
                queue.append(nb)
        peak = max(peak, len(queue))
    return _build_result(grid, "BFS", found, parent, explored, peak, t0)


def _best_first(
    grid: Grid,
    algorithm: str,
    heuristic_name: str | None,
    weight: float,
    use_g: bool,
    use_h: bool,
) -> SearchResult:
    """Kerangka best-first search berbasis heapq.

    Prioritas: UCS -> g(n); Greedy -> h(n); A* / Weighted A* -> g(n) + w*h(n).
    Tie-break: h terkecil, lalu urutan masuk (FIFO).
    """
    t0 = perf_counter()
    start, goal = grid.start, grid.goal
    h_fn = get_heuristic(heuristic_name) if use_h and heuristic_name else None

    def h(cell: Cell) -> float:
        return h_fn(cell, goal) if h_fn else 0.0

    def priority(g: float, hv: float) -> float:
        return (g if use_g else 0.0) + (weight * hv if use_h else 0.0)

    counter = itertools.count()
    g_score: dict[Cell, int] = {start: 0}
    parent: dict[Cell, Cell | None] = {start: None}
    h0 = h(start)
    heap: list[tuple[float, float, int, Cell]] = [
        (priority(0, h0), h0, next(counter), start)
    ]
    closed: set[Cell] = set()
    explored: list[Cell] = []
    peak = 1
    found = False

    while heap:
        _, _, _, cur = heapq.heappop(heap)
        if cur in closed:  # entri usang (sudah di-ekspansi dengan g lebih baik)
            continue
        closed.add(cur)
        explored.append(cur)
        if cur == goal:
            found = True
            break
        for nb in grid.neighbors(cur):
            if nb in closed:
                continue
            new_g = g_score[cur] + grid.cost(nb)
            if use_g:
                better = nb not in g_score or new_g < g_score[nb]
            else:  # Greedy: pointer parent ditetapkan saat pertama kali ditemukan
                better = nb not in g_score
            if better:
                g_score[nb] = new_g
                parent[nb] = cur
                hv = h(nb)
                heapq.heappush(heap, (priority(new_g, hv), hv, next(counter), nb))
        # frontier = node yang sudah ditemukan namun belum di-ekspansi
        peak = max(peak, len(g_score) - len(closed))

    return _build_result(
        grid, algorithm, found, parent, explored, peak, t0,
        heuristic_name if use_h else None, weight,
    )


def ucs(grid: Grid) -> SearchResult:
    """Uniform Cost Search: f(n) = g(n). Optimal untuk biaya sel non-negatif."""
    return _best_first(grid, "UCS", None, 1.0, use_g=True, use_h=False)


def greedy(grid: Grid, heuristic: str = "Manhattan") -> SearchResult:
    """Greedy Best-First Search: f(n) = h(n). Cepat namun tidak menjamin optimal."""
    return _best_first(grid, "Greedy", heuristic, 1.0, use_g=False, use_h=True)


def a_star(grid: Grid, heuristic: str = "Manhattan") -> SearchResult:
    """A*: f(n) = g(n) + h(n). Optimal bila heuristik admissible."""
    return _best_first(grid, "A*", heuristic, 1.0, use_g=True, use_h=True)


def weighted_a_star(
    grid: Grid, heuristic: str = "Manhattan", weight: float = 1.5
) -> SearchResult:
    """Weighted A*: f(n) = g(n) + w*h(n), w >= 1. Biaya <= w x optimal."""
    if weight < 1.0:
        raise ValueError("Bobot Weighted A* harus >= 1.0.")
    return _best_first(grid, "Weighted A*", heuristic, weight, use_g=True, use_h=True)


def run_algorithm(
    name: str, grid: Grid, heuristic: str = "Manhattan", weight: float = 1.5
) -> SearchResult:
    """Jalankan algoritma berdasarkan nama (lihat ALGORITHM_NAMES)."""
    if name == "BFS":
        return bfs(grid)
    if name == "UCS":
        return ucs(grid)
    if name == "Greedy":
        return greedy(grid, heuristic)
    if name == "A*":
        return a_star(grid, heuristic)
    if name == "Weighted A*":
        return weighted_a_star(grid, heuristic, weight)
    raise ValueError(f"Algoritma '{name}' tidak dikenal: {ALGORITHM_NAMES}")
