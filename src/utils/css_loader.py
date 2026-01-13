import streamlit as st
from pathlib import Path
import os

BASE_DIR = Path(__file__).parent.parent

def load_css(file_path: str):
    """Charge un fichier CSS externe dans Streamlit"""
    path = BASE_DIR / file_path
    if os.path.exists(path):
        with open(path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning(f"Fichier CSS introuvable : {path}")


def load_multiple_css(file_paths: list):
    """Charge plusieurs fichiers CSS en une fois"""
    for file_path in file_paths:
        load_css(file_path)