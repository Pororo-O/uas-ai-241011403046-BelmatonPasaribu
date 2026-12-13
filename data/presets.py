"""Tiga peta preset gudang dalam format teks ASCII.

Legenda: S awal, G tujuan, '.' kosong (1), '~' macet (3), '^' licin (5), '#' dinding.
"""
from __future__ import annotations

PRESET_STANDAR = """
S...............
.##.##.##.##.##.
.##.##.##.##.##.
................
.##.##.##.##.##.
.##.##.##.##.##.
................
.##.##.##.##.##.
.##.##.##.##.##.
................
.##.##.##.##.##.
...............G
"""

PRESET_MACET = """
............
.~~~~~~.....
.~~~~~~.....
............
....####....
S...~^^~...G
....####....
............
..~~~.......
..~~~.......
"""

PRESET_LABIRIN = """
S.#.....#.....#
#.#.###.#.###.#
#...#...#...#..
#.###.#####.#.#
#.....#.....#.#
###.###.#####.#
#...#...#.....#
#.###.###.#####
#.#...#.......#
#.#.###.###.#.#
#...#.....#...G
"""

PRESETS: dict[str, str] = {
    "Gudang Lorong Standar": PRESET_STANDAR,
    "Gudang Zona Biaya Tinggi (Macet)": PRESET_MACET,
    "Gudang Labirin Jalur Buntu": PRESET_LABIRIN,
}
