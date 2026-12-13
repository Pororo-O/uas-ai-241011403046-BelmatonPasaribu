"""Penjelasan berbasis aturan (rule-based, tanpa LLM) untuk hasil pencarian."""
from __future__ import annotations

from core.grid import Grid
from core.heuristics import HEURISTICS
from core.metrics import SearchResult

_INFO: dict[str, dict[str, str]] = {
    "BFS": {
        "karakter": (
            "Breadth-First Search menjelajah node lapis demi lapis (jumlah langkah "
            "terkecil lebih dulu) memakai antrean FIFO. Cocok bila semua langkah "
            "berbiaya sama dan yang dicari adalah rute dengan langkah paling sedikit."
        ),
        "batas": (
            "BFS mengabaikan biaya zona: rute dengan langkah paling sedikit dapat "
            "melewati zona macet/licin sehingga total biayanya jauh lebih mahal "
            "daripada rute optimal. BFS juga cenderung mengekspansi banyak node."
        ),
    },
    "UCS": {
        "karakter": (
            "Uniform Cost Search selalu mengekspansi node dengan biaya kumulatif g(n) "
            "terkecil (antrean prioritas). Ia memperhitungkan biaya zona sehingga "
            "menjamin rute berbiaya minimum, tanpa memakai petunjuk arah tujuan."
        ),
        "batas": (
            "UCS tidak tahu letak tujuan, sehingga menyebar ke segala arah dan "
            "mengekspansi banyak node (lebih boros komputasi daripada A*)."
        ),
    },
    "Greedy": {
        "karakter": (
            "Greedy Best-First Search hanya melihat perkiraan jarak ke tujuan h(n) "
            "dan selalu memilih node yang tampak paling dekat. Sangat cepat bila "
            "jalur menuju tujuan relatif lurus."
        ),
        "batas": (
            "Greedy tidak menjamin rute optimal karena mengabaikan biaya yang sudah "
            "ditempuh g(n); ia dapat tergoda melewati zona biaya tinggi atau "
            "terjebak di jalur buntu sebelum berputar balik."
        ),
    },
    "A*": {
        "karakter": (
            "A* menggabungkan biaya yang sudah ditempuh g(n) dan perkiraan sisa "
            "biaya h(n). Dengan heuristik admissible, A* menjamin rute optimal "
            "dengan ekspansi node yang biasanya jauh lebih sedikit daripada UCS."
        ),
        "batas": (
            "Kualitas A* bergantung pada heuristik: heuristik yang terlalu longgar "
            "(mis. Euclidean pada gerak 4 arah) membuat lebih banyak node "
            "diekspansi. Memori frontier juga bisa besar pada peta luas."
        ),
    },
    "Weighted A*": {
        "karakter": (
            "Weighted A* memperbesar pengaruh heuristik dengan bobot w >= 1 sehingga "
            "pencarian lebih condong ke tujuan (mendekati Greedy) namun masih "
            "memperhitungkan g(n). Dipilih saat kecepatan lebih penting daripada "
            "optimalitas mutlak."
        ),
        "batas": (
            "Weighted A* menukar optimalitas dengan kecepatan: biaya rute dapat "
            "mencapai w kali biaya optimal. Semakin besar w, semakin sedikit node "
            "diekspansi tetapi semakin besar risiko rute lebih mahal."
        ),
    },
}


def _formula(result: SearchResult) -> str:
    """Rumus skor prioritas sesuai algoritma."""
    name = result.algorithm
    if name == "BFS":
        return "Tidak memakai skor numerik; antrean FIFO memproses node berdasarkan urutan penemuan (kedalaman terkecil dulu)."
    if name == "UCS":
        return "f(n) = g(n), dengan g(n) = total biaya sel dari S sampai n."
    if name == "Greedy":
        return f"f(n) = h(n), dengan h(n) = jarak {result.heuristic_name} dari n ke G."
    if name == "A*":
        return (
            f"f(n) = g(n) + h(n), dengan g(n) biaya dari S ke n dan h(n) jarak "
            f"{result.heuristic_name} dari n ke G."
        )
    return (
        f"f(n) = g(n) + w·h(n) dengan w = {result.weight:g}; g(n) biaya dari S ke n "
        f"dan h(n) jarak {result.heuristic_name} dari n ke G."
    )


def _score_example(grid: Grid, result: SearchResult) -> str:
    """Contoh perhitungan skor pada node awal dan (bila ada) node tujuan."""
    if not result.heuristic_name:
        if result.algorithm == "UCS":
            tail = f" Pada tujuan, g(G) = {result.cost}." if result.found else ""
            return f"Pada node awal g(S) = 0.{tail}"
        return "Contoh: node awal berada di kedalaman 0, tetangganya di kedalaman 1, dan seterusnya."
    h = HEURISTICS[result.heuristic_name]
    h0 = h(grid.start, grid.goal)
    w = result.weight if result.algorithm == "Weighted A*" else 1.0
    if result.algorithm == "Greedy":
        f0 = h0
    else:
        f0 = w * h0
    text = f"Pada node awal: g(S) = 0, h(S) = {h0:.2f}, sehingga f(S) = {f0:.2f}."
    if result.found and result.algorithm != "Greedy":
        text += f" Pada tujuan: g(G) = {result.cost}, h(G) = 0, f(G) = {result.cost}."
    return text


def _guaranteed_optimal(result: SearchResult) -> bool:
    """Apakah algoritma menjamin rute berbiaya minimum (untuk biaya sel beragam)."""
    return result.algorithm in ("UCS", "A*") or (
        result.algorithm == "Weighted A*" and result.weight == 1.0
    )


def _zone_cells(grid: Grid, result: SearchResult) -> int:
    """Jumlah sel zona biaya tinggi yang dilewati rute (sel awal tidak dihitung)."""
    return sum(1 for cell in result.path[1:] if grid.cost(cell) > 1)


def _interpretation(
    grid: Grid, result: SearchResult, reference_cost: int | None
) -> list[str]:
    """Daftar kalimat interpretasi hasil."""
    if not result.found:
        return [
            f"Tidak ditemukan rute dari S ke G. Seluruh {result.nodes_expanded} sel "
            "yang dapat dijangkau dari S telah diekspansi tanpa bertemu G, "
            "sehingga tujuan kemungkinan terkurung rintangan.",
        ]
    lines = [f"Rute ditemukan: {result.steps} langkah dengan total biaya {result.cost}."]

    if reference_cost is not None:
        if result.cost == reference_cost:
            lines.append(f"Rute **optimal**: biayanya sama dengan biaya minimum ({reference_cost}).")
        else:
            diff = result.cost - reference_cost
            pct = diff / reference_cost * 100 if reference_cost else 0.0
            lines.append(
                f"Rute **tidak optimal**: biaya {result.cost} lebih mahal {diff} "
                f"({pct:.0f}%) dari biaya minimum {reference_cost}."
            )
    elif _guaranteed_optimal(result):
        lines.append("Algoritma ini menjamin rute optimal, sehingga hasil ini adalah biaya minimum.")
    else:
        lines.append("Algoritma ini tidak menjamin optimal; bandingkan dengan UCS/A* untuk memastikan.")

    zones = _zone_cells(grid, result)
    extra = result.cost - result.steps
    if zones:
        lines.append(
            f"Rute melewati {zones} sel zona biaya tinggi; zona ini menambah biaya "
            f"sebesar {extra} di atas jumlah langkah ({result.steps} langkah menjadi biaya {result.cost})."
        )
    else:
        lines.append("Rute tidak melewati zona biaya tinggi, sehingga biaya sama dengan jumlah langkah.")

    total = grid.passable_count()
    pct_explored = result.nodes_expanded / total * 100
    lines.append(
        f"Trade-off komputasi: {result.nodes_expanded} dari {total} sel dapat-dilalui "
        f"diekspansi ({pct_explored:.0f}%), dengan ukuran frontier puncak {result.frontier_peak} "
        f"dan waktu {result.execution_time_ms:.3f} ms."
    )
    if result.algorithm in ("Greedy", "Weighted A*"):
        lines.append(
            "Ekspansi yang lebih sedikit pada metode ini dibayar dengan risiko biaya "
            "rute lebih tinggi dibanding UCS/A*."
        )
    return lines


def explain(
    grid: Grid, result: SearchResult, reference_cost: int | None = None
) -> str:
    """Buat penjelasan (Markdown) hasil pencarian berbasis aturan.

    `reference_cost` adalah biaya optimal (mis. dari UCS) bila tersedia.
    """
    info = _INFO[result.algorithm]
    interp = "\n".join(f"- {line}" for line in _interpretation(grid, result, reference_cost))
    return (
        f"**1. Karakteristik algoritma — {result.label}**\n\n{info['karakter']}\n\n"
        f"**2. Perhitungan skor**\n\n{_formula(result)} {_score_example(grid, result)}\n\n"
        f"**3. Interpretasi hasil**\n\n{interp}\n\n"
        f"**4. Keterbatasan metode**\n\n{info['batas']}"
    )


def recommend(results: list[SearchResult]) -> str:
    """Ringkasan rekomendasi algoritma dari beberapa hasil pada skenario yang sama."""
    found = [r for r in results if r.found]
    if not found:
        return (
            "Tidak ada algoritma yang menemukan rute. Periksa apakah tujuan "
            "terkurung rintangan, lalu ubah peta atau titik S/G."
        )
    best_cost = min(r.cost for r in found)  # type: ignore[type-var]
    optimal = [r for r in found if r.cost == best_cost]
    top = min(optimal, key=lambda r: (r.nodes_expanded, r.execution_time_ms))
    lines = [
        f"- **Rekomendasi utama: {top.label}.** Biaya minimum {best_cost} dicapai dengan "
        f"hanya {top.nodes_expanded} node diekspansi — yang paling hemat di antara "
        "algoritma berbiaya minimum."
    ]
    worse = [r for r in found if r.cost > best_cost]
    for r in worse:
        pct = (r.cost - best_cost) / best_cost * 100
        lines.append(
            f"- {r.label} menghasilkan biaya {r.cost} (+{pct:.0f}% dari minimum) "
            f"dengan {r.nodes_expanded} node diekspansi."
        )
    fewest = min(found, key=lambda r: r.nodes_expanded)
    if fewest.cost > best_cost:
        lines.append(
            f"- Ekspansi paling sedikit dicapai {fewest.label} ({fewest.nodes_expanded} node), "
            "namun biaya rutenya tidak minimum: cocok bila kecepatan lebih penting daripada optimalitas."
        )
    missing = [r.label for r in results if not r.found]
    if missing:
        lines.append(f"- Tidak menemukan rute: {', '.join(missing)}.")
    return "\n".join(lines)
