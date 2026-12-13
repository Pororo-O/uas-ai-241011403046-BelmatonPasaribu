"""Cetak laporan hasil pengujian (Markdown) untuk disalin ke laporan PDF.

Jalankan dari folder warenav-ai:  python tests/run_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.scenarios import run_all_scenarios  # noqa: E402


def _cell(text: str) -> str:
    """Ratakan teks agar aman di sel tabel Markdown."""
    return text.replace("|", "/").replace("\n", " ")


def main() -> int:
    results = run_all_scenarios()
    print("# Laporan Pengujian WareNav AI\n")
    print("| ID | Skenario | Status |")
    print("|----|----------|--------|")
    for r in results:
        print(f"| {r.id} | {_cell(r.name)} | {r.status} |")
    lulus = sum(r.passed for r in results)
    print(f"\n**Ringkasan: {lulus}/{len(results)} skenario lulus.**\n")
    for r in results:
        print(f"## {r.id} — {r.name}  [{r.status}]\n")
        print(f"- **Input**: {_cell(r.input_desc)}")
        print(f"- **Hasil yang diharapkan**: {_cell(r.expected)}")
        print(f"- **Hasil aktual**: {_cell(r.actual)}")
        print(f"- **Analisis**: {_cell(r.analysis)}\n")
    return 0 if lulus == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
