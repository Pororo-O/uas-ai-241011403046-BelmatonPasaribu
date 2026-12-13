"""Modul grid: representasi peta gudang, parser ASCII, dan generator acak.

Koordinat selalu berbentuk (baris, kolom) dengan indeks mulai dari 0.
Modul ini murni logika (tanpa streamlit/matplotlib).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterable

Cell = tuple[int, int]

# Simbol ASCII -> biaya melangkah MASUK ke sel tersebut.
SYMBOL_COST: dict[str, int] = {".": 1, "~": 3, "^": 5}
WALL = "#"
START_SYMBOL = "S"
GOAL_SYMBOL = "G"

# Urutan tetangga: atas, bawah, kiri, kanan (4 arah, tanpa diagonal).
DIRECTIONS: tuple[Cell, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class Grid:
    """Peta gudang berbentuk grid.

    Atribut:
        rows, cols : dimensi grid.
        start, goal: titik awal (S) dan tujuan (G).
        obstacles  : himpunan sel dinding/rintangan.
        costs      : biaya sel yang bukan 1 (zona macet/licin). Sel lain berbiaya 1.
    """

    rows: int
    cols: int
    start: Cell
    goal: Cell
    obstacles: set[Cell] = field(default_factory=set)
    costs: dict[Cell, int] = field(default_factory=dict)

    def in_bounds(self, cell: Cell) -> bool:
        """True jika sel berada di dalam batas grid."""
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def passable(self, cell: Cell) -> bool:
        """True jika sel di dalam grid dan bukan rintangan."""
        return self.in_bounds(cell) and cell not in self.obstacles

    def cost(self, cell: Cell) -> int:
        """Biaya melangkah masuk ke sel (default 1)."""
        return self.costs.get(cell, 1)

    def neighbors(self, cell: Cell) -> list[Cell]:
        """Tetangga 4 arah yang dapat dilalui (atas, bawah, kiri, kanan)."""
        r, c = cell
        result = []
        for dr, dc in DIRECTIONS:
            nxt = (r + dr, c + dc)
            if self.passable(nxt):
                result.append(nxt)
        return result

    def passable_count(self) -> int:
        """Jumlah sel yang dapat dilalui."""
        return self.rows * self.cols - len(self.obstacles)

    def obstacle_density(self) -> float:
        """Rasio rintangan terhadap seluruh sel."""
        return len(self.obstacles) / (self.rows * self.cols)

    def to_ascii(self) -> str:
        """Ekspor grid ke teks ASCII (biaya 2-3 -> '~', biaya >=4 -> '^')."""
        lines = []
        for r in range(self.rows):
            chars = []
            for c in range(self.cols):
                cell = (r, c)
                if cell == self.start:
                    chars.append(START_SYMBOL)
                elif cell == self.goal:
                    chars.append(GOAL_SYMBOL)
                elif cell in self.obstacles:
                    chars.append(WALL)
                else:
                    cost = self.cost(cell)
                    chars.append("." if cost <= 1 else "~" if cost <= 3 else "^")
            lines.append("".join(chars))
        return "\n".join(lines)

    @classmethod
    def from_ascii(cls, text: str) -> "Grid":
        """Bangun Grid dari teks ASCII.

        Simbol: '.' kosong (1), '~' macet (3), '^' licin (5), '#' dinding,
        'S' awal, 'G' tujuan. Melempar ValueError jika format tidak valid.
        """
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if not lines:
            raise ValueError("Peta ASCII kosong.")
        width = len(lines[0])
        obstacles: set[Cell] = set()
        costs: dict[Cell, int] = {}
        starts: list[Cell] = []
        goals: list[Cell] = []
        for r, line in enumerate(lines):
            if len(line) != width:
                raise ValueError(
                    f"Baris {r} memiliki panjang {len(line)}, seharusnya {width}."
                )
            for c, ch in enumerate(line):
                cell = (r, c)
                if ch == WALL:
                    obstacles.add(cell)
                elif ch == START_SYMBOL:
                    starts.append(cell)
                elif ch == GOAL_SYMBOL:
                    goals.append(cell)
                elif ch in SYMBOL_COST:
                    if SYMBOL_COST[ch] != 1:
                        costs[cell] = SYMBOL_COST[ch]
                else:
                    raise ValueError(f"Simbol '{ch}' tidak dikenal di {cell}.")
        if len(starts) != 1 or len(goals) != 1:
            raise ValueError("Peta harus memuat tepat satu 'S' dan satu 'G'.")
        return cls(len(lines), width, starts[0], goals[0], obstacles, costs)


def generate_random_obstacles(
    rows: int,
    cols: int,
    density: float,
    seed: int,
    protected: Iterable[Cell] = (),
) -> set[Cell]:
    """Buat rintangan acak (reproducible berdasarkan seed), kecuali sel `protected`."""
    rng = random.Random(seed)
    banned = set(protected)
    candidates = [
        (r, c) for r in range(rows) for c in range(cols) if (r, c) not in banned
    ]
    count = min(round(density * rows * cols), len(candidates))
    return set(rng.sample(candidates, count))


def generate_random_cost_zones(
    rows: int,
    cols: int,
    density: float,
    seed: int,
    blocked: Iterable[Cell] = (),
    protected: Iterable[Cell] = (),
) -> dict[Cell, int]:
    """Buat zona biaya acak: ~65% berbiaya 3 (macet), sisanya 5 (licin)."""
    rng = random.Random(seed + 7919)
    banned = set(blocked) | set(protected)
    candidates = [
        (r, c) for r in range(rows) for c in range(cols) if (r, c) not in banned
    ]
    count = min(round(density * rows * cols), len(candidates))
    return {
        cell: (3 if rng.random() < 0.65 else 5)
        for cell in rng.sample(candidates, count)
    }


def random_grid(
    rows: int,
    cols: int,
    seed: int,
    obstacle_density: float = 0.2,
    zone_density: float = 0.15,
    start: Cell | None = None,
    goal: Cell | None = None,
) -> Grid:
    """Buat Grid acak yang dapat diulang: seed yang sama -> grid yang sama."""
    start = start if start is not None else (0, 0)
    goal = goal if goal is not None else (rows - 1, cols - 1)
    protected = {start, goal}
    obstacles = generate_random_obstacles(rows, cols, obstacle_density, seed, protected)
    costs = generate_random_cost_zones(
        rows, cols, zone_density, seed, blocked=obstacles, protected=protected
    )
    return Grid(rows, cols, start, goal, obstacles, costs)
