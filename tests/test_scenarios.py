"""Pengujian otomatis (pytest) untuk semua skenario dan beberapa unit penting."""
from __future__ import annotations

from pathlib import Path

import pytest

from core.algorithms import ALGORITHM_NAMES, run_algorithm, weighted_a_star
from core.grid import Grid
from core.validators import parse_cells
from data.presets import PRESETS
from tests.scenarios import SCENARIOS, run_scenario

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_scenario(scenario):
    result = run_scenario(scenario)
    assert result.passed, f"{result.id} gagal. Aktual: {result.actual}. {result.analysis}"


def test_minimal_lima_skenario():
    assert len(SCENARIOS) >= 5


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_minimal_10x10(name):
    grid = Grid.from_ascii(PRESETS[name])
    assert grid.rows >= 10 and grid.cols >= 10


@pytest.mark.parametrize("name", list(PRESETS))
def test_rute_valid_dan_tanpa_menembus_dinding(name):
    grid = Grid.from_ascii(PRESETS[name])
    for algo in ALGORITHM_NAMES:
        res = run_algorithm(algo, grid, weight=1.5)
        assert res.found
        assert res.path[0] == grid.start and res.path[-1] == grid.goal
        assert all(p not in grid.obstacles for p in res.path)


def test_core_tidak_mengimpor_streamlit_atau_matplotlib():
    for py in (ROOT / "core").glob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "import streamlit" not in text and "from streamlit" not in text, py.name
        assert "import matplotlib" not in text and "from matplotlib" not in text, py.name


def test_parse_cells():
    assert parse_cells("1,2; (3,4)\n5, 6") == [(1, 2), (3, 4), (5, 6)]
    assert parse_cells("") == []
    with pytest.raises(ValueError):
        parse_cells("1,2; abc")


def test_weighted_a_star_menolak_bobot_kurang_dari_satu():
    grid = Grid.from_ascii(PRESETS[list(PRESETS)[0]])
    with pytest.raises(ValueError):
        weighted_a_star(grid, "Manhattan", 0.5)
