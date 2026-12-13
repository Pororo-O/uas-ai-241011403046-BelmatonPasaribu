# WareNav AI

Simulasi pencarian rute robot gudang dengan Intelligent Search (BFS, UCS, Greedy, A*, Weighted A*).

```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q
python tests/run_report.py
```

Koordinat: `(baris, kolom)` berindeks 0. Folder `core/` murni logika AI (tanpa streamlit/matplotlib).
