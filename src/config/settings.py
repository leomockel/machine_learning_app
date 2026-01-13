import streamlit as st
from pathlib import Path

# Chemins du projet
PROJECT_ROOT = Path(__file__).parent.parent.parent
STATIC_DIR = PROJECT_ROOT / "static"
DATA_DIR = STATIC_DIR / "data"
IMAGES_DIR = STATIC_DIR / "images"

# Configuration Streamlit
PAGE_CONFIG = {
    "page_title": "Machine Learning App",
    "page_icon": "🚀",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Métadonnées de l'app
APP_INFO = {
    "title": "Application for Machine Learning processing",
    "description": "",
    "version": "1.0.0",
    "author": "Lionel Mockel"
}