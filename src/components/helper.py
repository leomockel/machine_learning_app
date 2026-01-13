import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split


@st.cache_data
def load_file(uploaded_file):
        if uploaded_file is None:
            return None
    
        # Get extension
        file_name = uploaded_file.name
        ext = file_name.split(".")[-1].lower()
    
        # Excel
        if ext in ["xlsx", "xls"]:
            df = pd.read_excel(uploaded_file)
            return df

        # CSV
        elif ext == "csv":
            # Lire les premières lignes pour détecter le séparateur
            first_bytes = uploaded_file.read(1024)
            uploaded_file.seek(0)
            sample = first_bytes.decode("ISO-8859-1")
            sep = ";" if ";" in sample else ","
                   
            decimal = "."
            df = pd.read_csv(uploaded_file, sep=sep, decimal=decimal, encoding="ISO-8859-1")
            return df
    
        else:
            st.error("File not supported")
            return None
        


@st.cache_data
def split(df, target, drop_col, stratify=False):
    X = df.drop(columns=[target] + list(drop_col))
    y = df[target]

    return train_test_split(
        X, y,
        test_size=0.2,
        stratify=y if stratify else None,
        random_state=42
    )