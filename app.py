"""Entry point Streamlit WareNav AI. Jalankan: streamlit run app.py"""
import streamlit as st

from ui import pages

st.set_page_config(page_title="WareNav AI", page_icon="🤖", layout="wide")
st.title("🤖 WareNav AI")
st.caption("Simulasi pencarian rute robot gudang dengan Intelligent Search")

tab_home, tab_sim, tab_cmp, tab_test = st.tabs(
    ["Beranda", "Simulasi", "Perbandingan", "Pengujian"]
)
with tab_home:
    pages.render_home()
with tab_sim:
    pages.render_simulation()
with tab_cmp:
    pages.render_comparison()
with tab_test:
    pages.render_tests()
