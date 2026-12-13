"""Halaman Streamlit: Beranda, Simulasi, Perbandingan, dan Pengujian."""
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from core.algorithms import ALGORITHM_NAMES, run_algorithm, ucs
from core.explainer import explain, recommend
from core.grid import (
    Cell,
    Grid,
    generate_random_cost_zones,
    generate_random_obstacles,
)
from core.heuristics import HEURISTICS
from core.metrics import SearchResult
from core.validators import parse_cells, validate_scenario, validate_weight
from data.presets import PRESETS
from tests.scenarios import SCENARIOS, run_all_scenarios
from ui.visualizer import comparison_chart, draw_grid, legend_figure

PRESET_PREFIX = "Preset: "
SRC_CUSTOM = "Custom (manual)"
SRC_RANDOM = "Acak (seed)"


def _show_fig(fig) -> None:
    """Tampilkan figure matplotlib lalu tutup agar memori tidak bocor."""
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ form skenario
def _single_cell(label: str, default: Cell, key: str, errors: list[str]) -> Cell | None:
    """Input satu sel 'baris,kolom'; menambahkan pesan ke `errors` bila salah."""
    text = st.text_input(label, value=f"{default[0]},{default[1]}", key=key)
    try:
        cells = parse_cells(text)
    except ValueError as exc:
        errors.append(f"{label}: {exc}")
        return None
    if len(cells) != 1:
        errors.append(f"{label}: isi tepat satu sel dengan format 'baris,kolom'.")
        return None
    return cells[0]


def _cells_area(label: str, key: str, errors: list[str], placeholder: str = "") -> list[Cell]:
    """Input daftar sel (text area); error format dikumpulkan ke `errors`."""
    text = st.text_area(label, key=key, placeholder=placeholder, height=70)
    try:
        return parse_cells(text)
    except ValueError as exc:
        errors.append(f"{label}: {exc}")
        return []


def scenario_form(prefix: str) -> tuple[Grid | None, list[str]]:
    """Form pemilihan peta dan skenario. Mengembalikan (Grid valid | None, daftar error)."""
    sources = [PRESET_PREFIX + name for name in PRESETS] + [SRC_CUSTOM, SRC_RANDOM]
    source = st.selectbox("Sumber peta", sources, key=f"{prefix}_source")

    def key(name: str) -> str:
        return f"{prefix}|{source}|{name}"

    errors: list[str] = []
    obstacles: set[Cell] = set()
    costs: dict[Cell, int] = {}

    if source.startswith(PRESET_PREFIX):
        base = Grid.from_ascii(PRESETS[source[len(PRESET_PREFIX):]])
        rows, cols = base.rows, base.cols
        obstacles, costs = set(base.obstacles), dict(base.costs)
        d_start, d_goal = base.start, base.goal
        st.caption(f"Ukuran peta preset: {rows}×{cols}. Titik S/G boleh diubah.")
    elif source == SRC_CUSTOM:
        c1, c2 = st.columns(2)
        rows = int(c1.number_input("Jumlah baris", 1, 100, 10, 1, key=key("rows")))
        cols = int(c2.number_input("Jumlah kolom", 1, 100, 10, 1, key=key("cols")))
        obstacles = set(_cells_area("Rintangan (baris,kolom; ...)", key("obs"), errors, "mis. 2,3; 2,4; 5,5"))
        for cell in _cells_area("Zona macet ~ (biaya 3)", key("z3"), errors, "mis. 4,4; 4,5"):
            costs[cell] = 3
        for cell in _cells_area("Zona licin ^ (biaya 5)", key("z5"), errors, "mis. 6,1; 6,2"):
            costs[cell] = 5
        d_start, d_goal = (0, 0), (9, 9)
    else:
        c1, c2, c3 = st.columns(3)
        rows = int(c1.number_input("Jumlah baris", 1, 100, 12, 1, key=key("rows")))
        cols = int(c2.number_input("Jumlah kolom", 1, 100, 12, 1, key=key("cols")))
        seed = int(c3.number_input("Seed", 0, 10**6, 42, 1, key=key("seed")))
        obs_density = st.slider("Kepadatan rintangan", 0.0, 0.7, 0.2, 0.05, key=key("od"))
        zone_density = st.slider("Kepadatan zona biaya", 0.0, 0.6, 0.15, 0.05, key=key("zd"))
        d_start, d_goal = (0, 0), (max(rows - 1, 0), max(cols - 1, 0))

    c1, c2 = st.columns(2)
    with c1:
        start = _single_cell("Titik awal S (baris,kolom)", d_start, key("start"), errors)
    with c2:
        goal = _single_cell("Titik tujuan G (baris,kolom)", d_goal, key("goal"), errors)
    if errors:
        return None, errors

    if source == SRC_RANDOM:
        protected = {c for c in (start, goal) if c is not None}
        obstacles = generate_random_obstacles(rows, cols, obs_density, seed, protected)
        costs = generate_random_cost_zones(rows, cols, zone_density, seed, obstacles, protected)

    errors = validate_scenario(rows, cols, obstacles, start, goal, costs=costs)
    if errors:
        return None, errors
    return Grid(rows, cols, start, goal, obstacles, costs), []  # type: ignore[arg-type]


def _algo_params(prefix: str, algorithm: str) -> tuple[str, float]:
    """Input heuristik dan bobot; dinonaktifkan bila tidak relevan."""
    uses_h = algorithm in ("Greedy", "A*", "Weighted A*")
    heuristic = st.selectbox(
        "Heuristik", list(HEURISTICS), key=f"{prefix}_heuristic", disabled=not uses_h
    )
    weight = st.number_input(
        "Bobot w (Weighted A*, ≥ 1.0)", 0.0, 10.0, 1.5, 0.1,
        key=f"{prefix}_weight", disabled=algorithm != "Weighted A*",
    )
    return heuristic, float(weight)


def _reset(prefix: str) -> None:
    """Hapus seluruh state widget/hasil berawalan `prefix` (tombol Reset)."""
    for k in list(st.session_state.keys()):
        if k.startswith(prefix) and not k.endswith(("_run", "_reset")):
            del st.session_state[k]


def _metrics_row(result: SearchResult) -> None:
    cols = st.columns(5)
    cols[0].metric("Rute", "Ditemukan" if result.found else "Tidak ada")
    cols[1].metric("Biaya total", result.cost if result.found else "—")
    cols[2].metric("Langkah", result.steps)
    cols[3].metric("Node dieksplorasi", result.nodes_expanded)
    cols[4].metric("Waktu (ms)", f"{result.execution_time_ms:.3f}")
    st.caption(f"Frontier puncak: {result.frontier_peak}")


# ------------------------------------------------------------------ Beranda
def render_home() -> None:
    st.header("WareNav AI — Navigasi Robot Gudang dengan Intelligent Search")
    st.markdown(
        """
**Masalah.** Robot gudang harus berpindah dari titik awal (S) ke titik tujuan (G) melewati
lorong, rak (dinding), dan area bermasalah seperti zona macet atau lantai licin yang
membuat perjalanan lebih mahal. Rute dengan langkah paling sedikit belum tentu rute termurah.

**Fungsi aplikasi.** WareNav AI mensimulasikan pencarian rute pada grid 4 arah, menampilkan
rute dan node yang dieksplorasi, menjelaskan hasilnya secara rule-based, membandingkan
lima algoritma pada skenario yang sama, serta menjalankan pengujian terukur.

**Mengapa Intelligent Search?** Ruang keadaan robot (posisi pada grid) berhingga dan
setiap langkah punya biaya jelas, sehingga masalah ini dapat dirumuskan sebagai pencarian
ruang keadaan. Metode *uninformed* (BFS, UCS) dan *informed* (Greedy, A*, Weighted A*)
memberi spektrum trade-off yang nyata antara optimalitas dan jumlah node yang dieksplorasi.
"""
    )
    st.subheader("Legenda peta")
    _show_fig(legend_figure())
    st.subheader("Ringkasan algoritma")
    st.markdown(
        """
| Algoritma | Skor prioritas | Menjamin biaya minimum? |
|---|---|---|
| BFS | antrean FIFO | Hanya jika semua biaya sama |
| UCS | g(n) | Ya |
| Greedy | h(n) | Tidak |
| A* | g(n) + h(n) | Ya (heuristik admissible) |
| Weighted A* | g(n) + w·h(n) | Tidak; biaya ≤ w × optimal |
"""
    )
    st.subheader("Panduan penggunaan")
    st.markdown(
        """
1. Buka tab **Simulasi**, pilih peta (preset, custom, atau acak), atur titik S/G, lalu pilih algoritma dan klik **Jalankan**.
2. Gunakan **Reset** untuk mengembalikan semua pengaturan ke nilai awal.
3. Buka tab **Perbandingan** untuk menjalankan beberapa algoritma pada peta yang sama.
4. Buka tab **Pengujian** untuk menjalankan ulang seluruh skenario uji dan melihat status Lulus/Gagal.

Koordinat ditulis sebagai `baris,kolom` dengan indeks mulai dari 0 (pojok kiri atas = `0,0`).
"""
    )


# ------------------------------------------------------------------ Simulasi
def render_simulation() -> None:
    st.header("Simulasi pencarian rute")
    col_form, col_out = st.columns([1, 1.7])

    with col_form:
        grid, errors = scenario_form("sim")
        algorithm = st.selectbox("Algoritma", ALGORITHM_NAMES, key="sim_algorithm")
        heuristic, weight = _algo_params("sim", algorithm)
        if algorithm == "Weighted A*":
            errors = errors + validate_weight(weight)
        show_explored = st.checkbox("Tampilkan node dieksplorasi", True, key="sim_explored")
        b1, b2 = st.columns(2)
        run = b1.button("▶ Jalankan", type="primary", key="sim_run")
        b2.button("↺ Reset", key="sim_reset", on_click=_reset, args=("sim",))

    with col_out:
        for msg in errors:
            st.error(msg)
        if run and not errors and grid is not None:
            result = run_algorithm(algorithm, grid, heuristic, weight)
            st.session_state["sim_last"] = {
                "grid": grid, "result": result, "ref": ucs(grid).cost,
                "explored": show_explored,
            }
        last = st.session_state.get("sim_last")
        if last is None:
            if grid is not None and not errors:
                st.info("Pratinjau peta. Klik **Jalankan** untuk mencari rute.")
                _show_fig(draw_grid(grid, title="Pratinjau peta"))
            return
        result: SearchResult = last["result"]
        _metrics_row(result)
        _show_fig(draw_grid(last["grid"], result, result.label, show_explored))
        with st.expander("Penjelasan hasil", expanded=True):
            st.markdown(explain(last["grid"], result, last["ref"]))


# ------------------------------------------------------------------ Perbandingan
def render_comparison() -> None:
    st.header("Perbandingan algoritma")
    with st.expander("Pengaturan skenario", expanded=True):
        grid, errors = scenario_form("cmp")
    selected = st.multiselect("Algoritma yang dibandingkan", ALGORITHM_NAMES, default=ALGORITHM_NAMES, key="cmp_algos")
    c1, c2 = st.columns(2)
    with c1:
        heuristic = st.selectbox("Heuristik", list(HEURISTICS), key="cmp_heuristic")
    with c2:
        weight = float(st.number_input("Bobot w (Weighted A*, ≥ 1.0)", 0.0, 10.0, 1.5, 0.1, key="cmp_weight"))
    if "Weighted A*" in selected:
        errors = errors + validate_weight(weight)
    if not selected:
        errors = errors + ["Pilih minimal satu algoritma."]
    for msg in errors:
        st.error(msg)

    b1, b2 = st.columns([1, 5])
    run = b1.button("▶ Bandingkan", type="primary", key="cmp_run")
    b2.button("↺ Reset", key="cmp_reset", on_click=_reset, args=("cmp",))

    if run and not errors and grid is not None:
        results = [run_algorithm(a, grid, heuristic, weight) for a in selected]
        st.session_state["cmp_last"] = {"grid": grid, "results": results, "ref": ucs(grid).cost}
    last = st.session_state.get("cmp_last")
    if last is None:
        return

    grid_l, results, ref = last["grid"], last["results"], last["ref"]
    st.subheader("Tabel perbandingan")
    st.dataframe([
        {
            "Algoritma": r.label,
            "Rute": "Ya" if r.found else "Tidak",
            "Biaya": r.cost if r.found else "-",
            "Optimal?": ("Ya" if r.cost == ref else "Tidak") if r.found else "-",
            "Langkah": r.steps,
            "Node dieksplorasi": r.nodes_expanded,
            "Frontier puncak": r.frontier_peak,
            "Waktu (ms)": round(r.execution_time_ms, 3),
        }
        for r in results
    ])
    st.subheader("Grafik perbandingan")
    _show_fig(comparison_chart(results))
    st.subheader("Visualisasi rute berdampingan")
    for i in range(0, len(results), 3):
        cols = st.columns(3)
        for col, r in zip(cols, results[i:i + 3]):
            with col:
                _show_fig(draw_grid(grid_l, r, r.label))
    st.subheader("Ringkasan rekomendasi")
    st.markdown(recommend(results))


# ------------------------------------------------------------------ Pengujian
def render_tests() -> None:
    st.header("Pengujian terukur")
    st.write(
        "Skenario didefinisikan di `tests/scenarios.py` dan juga dijalankan oleh pytest "
        "serta `tests/run_report.py`."
    )
    if st.button("▶ Jalankan ulang seluruh pengujian", type="primary", key="test_run"):
        st.session_state["test_results"] = run_all_scenarios()
    results = st.session_state.get("test_results")
    if results is None:
        st.subheader("Daftar skenario")
        st.table([
            {"ID": s.id, "Skenario": s.name, "Input": s.input_desc, "Hasil yang diharapkan": s.expected}
            for s in SCENARIOS
        ])
        return
    lulus = sum(r.passed for r in results)
    (st.success if lulus == len(results) else st.warning)(f"{lulus} dari {len(results)} skenario lulus.")
    st.table([
        {
            "ID": r.id, "Skenario": r.name, "Input": r.input_desc,
            "Hasil yang diharapkan": r.expected, "Hasil aktual": r.actual,
            "Status": r.status, "Analisis": r.analysis,
        }
        for r in results
    ])
