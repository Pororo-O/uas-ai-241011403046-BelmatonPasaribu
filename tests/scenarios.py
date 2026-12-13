"""Skenario pengujian terukur WareNav AI.

Setiap skenario punya: ID, nama, deskripsi input, hasil yang diharapkan, dan
fungsi `runner` yang mengukur hasil aktual serta menyimpulkan Lulus/Gagal.
Dipakai bersama oleh pytest, laporan terminal, dan tab Pengujian di Streamlit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from core.algorithms import ALGORITHM_NAMES, a_star, bfs, run_algorithm, ucs, weighted_a_star
from core.grid import Grid, random_grid
from core.metrics import path_cost
from core.validators import validate_scenario
from data.presets import PRESETS

PRESET_STANDAR, PRESET_MACET, _ = list(PRESETS)

# Peta acak (seed 205, 14x14, rintangan 15%, zona 30%) dibekukan sebagai ASCII
# agar hasil pengujian tidak bergantung pada versi Python.
WEIGHTED_MAP = """
S~#..^.^.....^
.~...~.^.#..##
^....#.~.~..~.
.....#^^.##..~
.^##~.^~~~.~..
.#~.^.~#.....#
..#..~..^...^.
~..~.~~~~....~
#.~~~..~#~..#.
^^#..#.#.~..#~
.~~....^..#^.~
..^~...#~.....
.~..^~.#.~##^#
....#.~.~#.~.G
"""

# Goal (5,5) terkurung dinding di keempat sisinya.
NO_PATH_MAP = """
S.........
..........
..........
..........
....###...
....#G#...
....###...
..........
..........
..........
"""


@dataclass
class ScenarioOutcome:
    """Hasil pengukuran satu skenario."""

    passed: bool
    actual: str
    analysis: str


@dataclass
class Scenario:
    """Definisi skenario pengujian."""

    id: str
    name: str
    input_desc: str
    expected: str
    runner: Callable[[], ScenarioOutcome]


@dataclass
class ScenarioResult:
    """Hasil lengkap skenario (untuk tabel/laporan)."""

    id: str
    name: str
    input_desc: str
    expected: str
    actual: str
    passed: bool
    analysis: str

    @property
    def status(self) -> str:
        return "Lulus" if self.passed else "Gagal"


def reference_optimal_cost(grid: Grid) -> int | None:
    """Biaya optimal via relaksasi Bellman-Ford (independen dari heapq/algoritma uji)."""
    dist: dict[tuple[int, int], int] = {grid.start: 0}
    changed = True
    while changed:
        changed = False
        for r in range(grid.rows):
            for c in range(grid.cols):
                cell = (r, c)
                if cell in grid.obstacles or cell == grid.start:
                    continue
                best = min(
                    (dist[nb] + grid.cost(cell) for nb in grid.neighbors(cell) if nb in dist),
                    default=None,
                )
                if best is not None and best < dist.get(cell, 10**9):
                    dist[cell] = best
                    changed = True
    return dist.get(grid.goal)


def _verdict(checks: list[tuple[str, bool]]) -> tuple[bool, str]:
    """Gabungkan daftar (deskripsi, lolos?) menjadi status dan ringkasan analisis."""
    failed = [d for d, ok in checks if not ok]
    if not failed:
        return True, f"Seluruh {len(checks)} pemeriksaan terpenuhi: " + "; ".join(d for d, _ in checks) + "."
    return False, "Pemeriksaan gagal: " + "; ".join(failed) + "."


# ---------------------------------------------------------------- S1
def _run_s1() -> ScenarioOutcome:
    grid = Grid.from_ascii(PRESETS[PRESET_STANDAR])
    ref = reference_optimal_cost(grid)
    u = ucs(grid)
    am = a_star(grid, "Manhattan")
    ae = a_star(grid, "Euclidean")
    checks = [
        ("referensi independen = 26", ref == 26),
        ("UCS optimal", u.found and u.cost == 26),
        ("A* Manhattan optimal", am.found and am.cost == 26),
        ("A* Euclidean optimal", ae.found and ae.cost == 26),
        ("biaya hasil = path_cost ulang", all(path_cost(grid, r.path) == r.cost for r in (u, am, ae))),
        ("A* Manhattan mengekspansi <= UCS", am.nodes_expanded <= u.nodes_expanded),
    ]
    passed, analysis = _verdict(checks)
    actual = (
        f"referensi={ref}; UCS biaya={u.cost}, node={u.nodes_expanded}; "
        f"A*(Manhattan) biaya={am.cost}, node={am.nodes_expanded}; "
        f"A*(Euclidean) biaya={ae.cost}, node={ae.nodes_expanded}"
    )
    return ScenarioOutcome(passed, actual, analysis)


# ---------------------------------------------------------------- S2
def _run_s2() -> ScenarioOutcome:
    grid = Grid.from_ascii(PRESETS[PRESET_MACET])
    ref = reference_optimal_cost(grid)
    b, u, a = bfs(grid), ucs(grid), a_star(grid, "Manhattan")
    checks = [
        ("referensi independen = 15", ref == 15),
        ("UCS biaya 15", u.cost == 15),
        ("A* biaya 15", a.cost == 15),
        ("BFS biaya 23 (melewati zona)", b.cost == 23),
        ("BFS lebih mahal dari UCS/A*", b.cost is not None and b.cost > u.cost and b.cost > a.cost),
        ("BFS langkah lebih sedikit (11 < 15)", b.steps == 11 and b.steps < u.steps),
    ]
    passed, analysis = _verdict(checks)
    actual = (
        f"referensi={ref}; BFS biaya={b.cost}, langkah={b.steps}; "
        f"UCS biaya={u.cost}, langkah={u.steps}; A* biaya={a.cost}, langkah={a.steps}"
    )
    analysis += " BFS memilih koridor terpendek yang penuh zona macet, sedangkan UCS/A* memilih memutar."
    return ScenarioOutcome(passed, actual, analysis)


# ---------------------------------------------------------------- S3
def _run_s3() -> ScenarioOutcome:
    grid = Grid.from_ascii(NO_PATH_MAP)
    results = [run_algorithm(n, grid, "Manhattan", 2.0) for n in ALGORITHM_NAMES]
    reachable = grid.passable_count() - 1  # semua sel bebas kecuali G yang terkurung
    checks = [
        ("semua algoritma found=False", all(not r.found for r in results)),
        ("path kosong & biaya None", all(r.path == [] and r.cost is None for r in results)),
        (f"seluruh {reachable} sel terjangkau habis diekspansi", all(r.nodes_expanded == reachable for r in results)),
    ]
    passed, analysis = _verdict(checks)
    actual = "; ".join(f"{r.algorithm}: found={r.found}, node={r.nodes_expanded}" for r in results)
    return ScenarioOutcome(passed, actual, analysis)


# ---------------------------------------------------------------- S4
def _run_s4() -> ScenarioOutcome:
    grid = Grid.from_ascii(WEIGHTED_MAP)
    w = 3.0
    ref = reference_optimal_cost(grid)
    a = a_star(grid, "Manhattan")
    wa = weighted_a_star(grid, "Manhattan", w)
    checks = [
        ("A* optimal (= referensi)", a.cost == ref),
        ("Weighted A* menemukan rute", wa.found),
        ("node Weighted A* < node A*", wa.nodes_expanded < a.nodes_expanded),
        ("biaya Weighted A* >= optimal", wa.cost is not None and wa.cost >= ref),
        (f"biaya Weighted A* <= w x optimal ({w:g}x{ref})", wa.cost is not None and wa.cost <= w * ref),
    ]
    passed, analysis = _verdict(checks)
    actual = (
        f"A*: biaya={a.cost}, node={a.nodes_expanded}; "
        f"Weighted A* (w={w:g}): biaya={wa.cost}, node={wa.nodes_expanded}"
    )
    analysis += " Weighted A* mengekspansi jauh lebih sedikit node dengan kenaikan biaya yang masih di bawah batas w x optimal."
    return ScenarioOutcome(passed, actual, analysis)


# ---------------------------------------------------------------- S5
def _run_s5() -> ScenarioOutcome:
    ok_obstacles = {(1, 1)}
    cases = [
        ("goal di luar batas", validate_scenario(10, 10, ok_obstacles, (0, 0), (10, 10)), "luar batas"),
        ("S menabrak rintangan", validate_scenario(10, 10, {(0, 0)}, (0, 0), (9, 9)), "menabrak"),
        ("ukuran 8x8", validate_scenario(8, 8, set(), (0, 0), (7, 7)), "minimal"),
        ("S sama dengan G", validate_scenario(10, 10, set(), (3, 3), (3, 3)), "tidak boleh sama"),
        ("bobot 0.5", validate_scenario(10, 10, set(), (0, 0), (9, 9), weight=0.5), ">= 1.0"),
        (
            "kepadatan 70%",
            validate_scenario(10, 10, {(r, c) for r in range(10) for c in range(10) if (r, c) not in {(0, 0), (9, 9)} and r * 10 + c < 72}, (0, 0), (9, 9)),
            "tidak wajar",
        ),
    ]
    valid = validate_scenario(10, 10, ok_obstacles, (0, 0), (9, 9), weight=1.5)
    checks = [(f"{label} ditolak", any(key in e for e in errs)) for label, errs, key in cases]
    checks.append(("skenario valid tidak menghasilkan error", valid == []))
    passed, analysis = _verdict(checks)
    actual = "; ".join(f"{label}: {len(errs)} error" for label, errs, _ in cases) + f"; skenario valid: {len(valid)} error"
    return ScenarioOutcome(passed, actual, analysis)


# ---------------------------------------------------------------- S6
def _run_s6() -> ScenarioOutcome:
    g1 = random_grid(12, 12, seed=42)
    g2 = random_grid(12, 12, seed=42)
    g3 = random_grid(12, 12, seed=43)
    r1, r2 = a_star(g1), a_star(g2)
    checks = [
        ("seed sama -> peta identik", g1.obstacles == g2.obstacles and g1.costs == g2.costs),
        ("seed berbeda -> peta berbeda", g1.obstacles != g3.obstacles),
        ("hasil A* identik pada seed sama", (r1.found, r1.cost, r1.explored_order) == (r2.found, r2.cost, r2.explored_order)),
    ]
    passed, analysis = _verdict(checks)
    actual = f"seed 42: {len(g1.obstacles)} rintangan, {len(g1.costs)} zona; hasil A* sama={r1.explored_order == r2.explored_order}"
    return ScenarioOutcome(passed, actual, analysis)


SCENARIOS: list[Scenario] = [
    Scenario(
        "S1", "Peta normal: optimalitas UCS dan A*",
        f"Preset '{PRESET_STANDAR}' (12×16), S=(0,0), G=(11,15); UCS, A* Manhattan, A* Euclidean.",
        "UCS dan A* menemukan rute berbiaya 26 (sama dengan referensi Bellman-Ford); A* mengekspansi ≤ UCS.",
        _run_s1,
    ),
    Scenario(
        "S2", "Zona biaya tinggi: BFS vs UCS/A*",
        f"Preset '{PRESET_MACET}' (10×12), S=(5,0), G=(5,11); BFS, UCS, A*.",
        "UCS dan A* berbiaya 15 (memutar); BFS berbiaya 23 dengan 11 langkah karena melewati zona macet.",
        _run_s2,
    ),
    Scenario(
        "S3", "Peta tanpa jalur (goal terisolasi)",
        "Peta 10×10, G=(5,5) dikelilingi dinding; kelima algoritma dijalankan.",
        "Semua algoritma found=False, path kosong, biaya None, tanpa error; seluruh 91 sel terjangkau habis diekspansi.",
        _run_s3,
    ),
    Scenario(
        "S4", "Weighted A*: trade-off node vs biaya",
        "Peta acak 14×14 (seed 205, zona biaya 30%), A* vs Weighted A* (w=3).",
        "Weighted A* mengekspansi lebih sedikit node dari A*; biayanya ≥ optimal dan ≤ 3× optimal.",
        _run_s4,
    ),
    Scenario(
        "S5", "Validasi input salah",
        "Goal di luar batas, S menabrak rintangan, ukuran 8×8, S=G, bobot 0.5, kepadatan rintangan 70%, plus satu skenario valid.",
        "Setiap input salah ditolak dengan pesan error yang jelas; skenario valid tidak menghasilkan error.",
        _run_s5,
    ),
    Scenario(
        "S6", "Reproducibility generator acak",
        "random_grid 12×12 dengan seed 42 (dua kali) dan seed 43.",
        "Seed sama menghasilkan peta dan hasil A* identik; seed berbeda menghasilkan peta berbeda.",
        _run_s6,
    ),
]


def run_scenario(scenario: Scenario) -> ScenarioResult:
    """Jalankan satu skenario; exception tak terduga dianggap Gagal."""
    try:
        out = scenario.runner()
    except Exception as exc:  # noqa: BLE001 - dilaporkan sebagai kegagalan uji
        out = ScenarioOutcome(False, f"Exception: {exc!r}", "Skenario melempar exception tak terduga.")
    return ScenarioResult(
        scenario.id, scenario.name, scenario.input_desc, scenario.expected,
        out.actual, out.passed, out.analysis,
    )


def run_all_scenarios() -> list[ScenarioResult]:
    """Jalankan seluruh skenario."""
    return [run_scenario(s) for s in SCENARIOS]
