"""Visualisasi grid, zona biaya, node dieksplorasi, rute, dan grafik perbandingan."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from core.grid import Cell, Grid  # noqa: E402
from core.metrics import SearchResult  # noqa: E402

COLOR_EMPTY = "#FFFFFF"
COLOR_MID = "#FFD59A"      # biaya 2-3 (macet)
COLOR_HIGH = "#F4876B"     # biaya >= 4 (licin)
COLOR_WALL = "#37474F"
COLOR_EXPLORED = "#64B5F6"
COLOR_PATH = "#6A1B9A"
COLOR_START = "#2E7D32"
COLOR_GOAL = "#C62828"


def _cell_color(grid: Grid, cell: Cell) -> str:
    if cell in grid.obstacles:
        return COLOR_WALL
    cost = grid.cost(cell)
    if cost <= 1:
        return COLOR_EMPTY
    return COLOR_MID if cost <= 3 else COLOR_HIGH


def draw_grid(
    grid: Grid,
    result: SearchResult | None = None,
    title: str = "",
    show_explored: bool = True,
) -> Figure:
    """Gambar grid lengkap dengan rintangan, zona biaya, node dieksplorasi, dan rute."""
    size = (max(4.0, grid.cols * 0.42), max(3.5, grid.rows * 0.42))
    fig, ax = plt.subplots(figsize=size)

    img = np.zeros((grid.rows, grid.cols, 3))
    for r in range(grid.rows):
        for c in range(grid.cols):
            img[r, c] = to_rgb(_cell_color(grid, (r, c)))
    if result is not None and show_explored:
        blue = np.array(to_rgb(COLOR_EXPLORED))
        for cell in result.explored_order:
            if cell not in grid.obstacles:
                img[cell[0], cell[1]] = 0.55 * img[cell[0], cell[1]] + 0.45 * blue
    ax.imshow(img, interpolation="nearest", aspect="equal")

    ax.set_xticks(np.arange(-0.5, grid.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.rows, 1), minor=True)
    ax.grid(which="minor", color="#B0BEC5", linewidth=0.5)
    step = 1 if max(grid.rows, grid.cols) <= 24 else 5
    ax.set_xticks(range(0, grid.cols, step))
    ax.set_yticks(range(0, grid.rows, step))
    ax.tick_params(which="both", length=0, labelsize=6)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if result is not None and result.found:
        ax.plot(
            [c for _, c in result.path], [r for r, _ in result.path],
            color=COLOR_PATH, linewidth=2.2, marker="o", markersize=3, zorder=3,
        )
    for cell, label, color in ((grid.start, "S", COLOR_START), (grid.goal, "G", COLOR_GOAL)):
        ax.text(
            cell[1], cell[0], label, ha="center", va="center", color="white",
            fontsize=8, fontweight="bold", zorder=4,
            bbox=dict(boxstyle="circle,pad=0.2", fc=color, ec="none"),
        )
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def legend_figure() -> Figure:
    """Gambar legenda peta (warna dan simbol)."""
    fig, ax = plt.subplots(figsize=(8, 1.1))
    ax.axis("off")
    handles = [
        Patch(fc=COLOR_EMPTY, ec="#B0BEC5", label="Kosong (biaya 1)"),
        Patch(fc=COLOR_MID, ec="#B0BEC5", label="~ Macet (biaya 3)"),
        Patch(fc=COLOR_HIGH, ec="#B0BEC5", label="^ Licin (biaya 5)"),
        Patch(fc=COLOR_WALL, label="# Dinding/rintangan"),
        Patch(fc=COLOR_EXPLORED, label="Node dieksplorasi"),
        Line2D([0], [0], color=COLOR_PATH, lw=2, marker="o", ms=4, label="Rute hasil"),
        Line2D([0], [0], marker="o", color="w", mfc=COLOR_START, ms=9, label="S (awal)"),
        Line2D([0], [0], marker="o", color="w", mfc=COLOR_GOAL, ms=9, label="G (tujuan)"),
    ]
    ax.legend(handles=handles, loc="center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def comparison_chart(results: list[SearchResult]) -> Figure:
    """Grafik batang sederhana: biaya rute, node dieksplorasi, dan waktu eksekusi."""
    labels = [r.label for r in results]
    palette = ["#5C6BC0", "#26A69A", "#FFA726", "#EF5350", "#AB47BC", "#8D6E63"]
    series = [
        ("Biaya rute", [r.cost or 0 for r in results],
         [str(r.cost) if r.cost is not None else "N/A" for r in results]),
        ("Node dieksplorasi", [r.nodes_expanded for r in results],
         [str(r.nodes_expanded) for r in results]),
        ("Waktu (ms)", [r.execution_time_ms for r in results],
         [f"{r.execution_time_ms:.2f}" for r in results]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (title, values, texts) in zip(axes, series):
        bars = ax.bar(range(len(results)), values, color=palette[: len(results)])
        ax.bar_label(bars, labels=texts, fontsize=7)
        ax.set_xticks(range(len(results)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
