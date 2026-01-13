import streamlit as st
import numpy as np
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score

import plotly.graph_objects as go
import components.plot as pl #type:ignore


def metrics_display(model_type, model, y_test, y_pred, y_proba, graphs):
    if model_type == "Classifier":
        accuracy = model.score(st.session_state.X_test, st.session_state.y_test)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        st.write("Accuracy", round(accuracy,3))
        st.write("Precision", round(precision,3))
        st.write("Recall", round(recall,3))
        st.write("f1_score", round(f1,3))
        st.write("roc_auc_score", round(roc_auc,3))

        pl.plot_perf_class(graphs)

    else :
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        st.write("MAE:", round(mae,3))
        st.write("RMSE:", round(rmse,3))
        st.write("R²:", round(r2,3))

        pl.plot_perf_reg(graphs)

