import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.metrics import RocCurveDisplay, roc_curve, auc
from sklearn.metrics import PrecisionRecallDisplay, precision_recall_curve, average_precision_score


##################################   CLASSIFIER PLOT   #####################################

@st.cache_data
def fig_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Pred 0", "Pred 1"],
            y=["True 0", "True 1"],
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            showscale=False
        )
    )

    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted label",
        yaxis_title="True label"
    )

    return fig

@st.cache_data
def fig_roc_curve(y_test, y_proba):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name=f"AUC = {roc_auc:.3f}"
    ))

    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        line=dict(dash="dash"),
        name="Random"
    ))

    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate"
    )

    return fig

@st.cache_data
def fig_pr_curve(y_test, y_proba):
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=recall,
        y=precision,
        mode="lines",
        name=f"AP = {ap:.3f}"
    ))

    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision"
    )

    return fig


def plot_perf_class(graphs):
    if "Confusion matrix" in graphs:
        st.subheader("Confusion matrix")
        st.plotly_chart(
            fig_confusion_matrix(
                st.session_state.y_test,
                st.session_state.y_pred
            ),
            use_container_width=True
        )

    if "ROC Curve" in graphs:
        st.subheader("ROC Curve")
        st.plotly_chart(
            fig_roc_curve(
                st.session_state.y_test,
                st.session_state.y_proba
            ),
            use_container_width=True
        )

    if "Precision-Recall curve" in graphs:
        st.subheader("Precision-Recall curve")
        st.plotly_chart(
            fig_pr_curve(
                st.session_state.y_test,
                st.session_state.y_proba
            ),
            use_container_width=True
        )


##################################   REGRESSOR PLOT   #####################################

@st.cache_data
def pred_vs_actual(y_test, y_pred):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=y_test,
            y=y_pred,
            mode="markers",
            name="Predictions"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=y_test,
            y=y_test,
            mode="lines",
            name="Perfect prediction"
        )
    )

    fig.update_layout(
        xaxis_title="Actual values",
        yaxis_title="Predicted values"
    )

    return fig   


@st.cache_data
def residual_plot(y_test, y_pred):
    residuals = y_test - y_pred
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residuals"
        )
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="red",
        annotation_text="Zero error"
    )

    fig.update_layout(
        xaxis_title="Predicted values",
        yaxis_title="Residuals",
        title="Residual plot"
    )

    return fig   


@st.cache_data
def error_distrib(y_test, y_pred):
    residuals = y_test - y_pred
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=20,
            name="Residuals distribution"
        )
    )

    fig.update_layout(
        xaxis_title="Residual value",
        yaxis_title="Count",
        title="Residuals distribution"
    )

    return fig 


def plot_perf_reg(graphs):
    if "Predicted vs Actual" in graphs:
        st.subheader("Predicted vs Actual")
        st.plotly_chart(
            pred_vs_actual(
                st.session_state.y_test,
                st.session_state.y_pred
            ),
            use_container_width=True
        )

    if "Residual plot" in graphs:
        st.subheader("Residual plot")
        st.plotly_chart(
            residual_plot(
                st.session_state.y_test,
                st.session_state.y_pred
            ),
            use_container_width=True
        )

    if "Residuals distribution" in graphs:
        st.subheader("Residuals distribution")
        st.plotly_chart(
            error_distrib(
                st.session_state.y_test,
                st.session_state.y_pred
            ),
            use_container_width=True
        )

