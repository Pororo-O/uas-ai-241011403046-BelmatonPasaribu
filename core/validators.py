"""Validasi input skenario dan parser koordinat sel."""
from __future__ import annotations

import re
from typing import Iterable

from core.grid import Cell

MIN_SIZE = 10
MAX_SIZE = 100
MAX_OBSTACLE_DENSITY = 0.6

# Mendukung "(1,2)" maupun "1,2"; pemisah bebas: spasi, ';', atau baris baru.
_CELL_RE = re.compile(
    r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)|(-?\d+)\s*,\s*(-?\d+)"
)


def parse_cells(text: str | None) -> list[Cell]:
    """Parse teks koordinat 'baris,kolom' menjadi daftar sel.

    Contoh: "1,2; 3,4" atau "(1,2) (3,4)". Melempar ValueError bila ada
    bagian teks yang tidak berformat koordinat.
    """
    if text is None or not text.strip():
        return []
    cells: list[Cell] = []
    for m in _CELL_RE.finditer(text):
        a, b = (m.group(1), m.group(2)) if m.group(1) is not None else (m.group(3), m.group(4))
        cells.append((int(a), int(b)))
    leftover = re.sub(r"[\s;,]", "", _CELL_RE.sub("", text))
    if leftover:
        raise ValueError(
            f"Format koordinat salah di '{leftover}'. Gunakan 'baris,kolom' "
            "dipisah titik koma, mis. '1,2; 3,4'."
        )
    return cells


def validate_weight(weight: float) -> list[str]:
    """Validasi bobot Weighted A* (harus >= 1.0)."""
    try:
        w = float(weight)
    except (TypeError, ValueError):
        return ["Bobot Weighted A* harus berupa angka."]
    if w < 1.0:
        return [f"Bobot Weighted A* harus >= 1.0 (diberikan {w:g})."]
    return []


def _is_cell(value: object) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    )


def validate_scenario(
    rows: int,
    cols: int,
    obstacles: Iterable[Cell],
    start: Cell | None,
    goal: Cell | None,
    weight: float = 1.0,
    costs: dict[Cell, int] | None = None,
) -> list[str]:
    """Validasi skenario; mengembalikan daftar pesan error (kosong = valid)."""
    errors: list[str] = []
    obstacles = list(obstacles)
    costs = costs or {}

    if not (isinstance(rows, int) and isinstance(cols, int)):
        return ["Ukuran grid harus berupa bilangan bulat."]
    if rows < MIN_SIZE or cols < MIN_SIZE:
        errors.append(
            f"Ukuran grid minimal {MIN_SIZE}×{MIN_SIZE} (diberikan {rows}×{cols})."
        )
    if rows > MAX_SIZE or cols > MAX_SIZE:
        errors.append(f"Ukuran grid maksimal {MAX_SIZE}×{MAX_SIZE}.")
    if rows < 1 or cols < 1:
        return errors

    def in_bounds(cell: Cell) -> bool:
        return 0 <= cell[0] < rows and 0 <= cell[1] < cols

    for label, cell in (("S (awal)", start), ("G (tujuan)", goal)):
        if cell is None:
            errors.append(f"Titik {label} wajib diisi.")
        elif not _is_cell(cell):
            errors.append(f"Format titik {label} salah; gunakan (baris, kolom).")
        elif not in_bounds(cell):
            errors.append(
                f"Titik {label} {cell} berada di luar batas grid {rows}×{cols}."
            )

    bad_format = [o for o in obstacles if not _is_cell(o)]
    if bad_format:
        errors.append(f"Format rintangan salah: {bad_format[:3]}.")
    good = [o for o in obstacles if _is_cell(o)]
    outside = [o for o in good if not in_bounds(o)]
    if outside:
        errors.append(f"Rintangan di luar batas grid: {sorted(outside)[:5]}.")
    outside_costs = [c for c in costs if _is_cell(c) and not in_bounds(c)]
    if outside_costs:
        errors.append(f"Zona biaya di luar batas grid: {sorted(outside_costs)[:5]}.")
    if any(v < 1 for v in costs.values()):
        errors.append("Biaya sel harus bilangan bulat >= 1.")

    if _is_cell(start) and _is_cell(goal) and start == goal:
        errors.append("Titik S dan G tidak boleh sama.")
    obstacle_set = set(good)
    if _is_cell(start) and start in obstacle_set:
        errors.append(f"Titik S {start} menabrak rintangan.")
    if _is_cell(goal) and goal in obstacle_set:
        errors.append(f"Titik G {goal} menabrak rintangan.")

    density = len(obstacle_set) / (rows * cols)
    if density > MAX_OBSTACLE_DENSITY:
        errors.append(
            f"Kepadatan rintangan {density:.0%} tidak wajar "
            f"(maksimal {MAX_OBSTACLE_DENSITY:.0%})."
        )

    errors.extend(validate_weight(weight))
    return errors
