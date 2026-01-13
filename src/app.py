import streamlit as st

from config.settings import PAGE_CONFIG, APP_INFO
import components.helper as he
import components.model_class as mc
import components.model_reg as mr
import components.prediction as pr
from utils.css_loader import load_multiple_css # type:ignore
    
st.set_page_config(**PAGE_CONFIG)

css_files = ["styles/components.css"]
load_multiple_css(css_files)

# Interface principale
st.markdown(f"""
<div class="main-header">
    <h1>🚀 {APP_INFO['title']}</h1>
    <p>{APP_INFO['description']}</p>
</div>
""", unsafe_allow_html=True)


if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

if "df" not in st.session_state:
    st.session_state.df = None

with st.expander("📂 Import a file"):
    uploaded_file = st.file_uploader(
    "Upload your dataset",
    type=["csv","xls","xlsx"],
    key=f"uploader_{st.session_state.uploader_key}"
    ) 

if uploaded_file is not None and st.session_state.df is None:
    st.session_state.df = he.load_file(uploaded_file)


if st.sidebar.button("Reset App"):
    next_uploader_key = st.session_state.get("uploader_key", 0) + 1
    st.session_state.clear()
    st.cache_data.clear()
    st.cache_resource.clear()
    st.session_state["uploader_key"] = next_uploader_key
    st.session_state["df"] = None
    st.rerun()

if st.sidebar.checkbox("Display dataframe", False):
    st.dataframe(st.session_state.df.head(10))


target = st.text_input("Select your target", key="target")
    
st.multiselect(
    "Select non eligible columns",
    options=st.session_state.df.columns.tolist()
    if st.session_state.df is not None
    else [],
    key="drop_col",
    disabled=st.session_state.df is None
)

for k in ["X_train", "X_test", "y_train", "y_test"]:
    if k not in st.session_state:
        st.session_state[k] = None

col1, col2 = st.columns([1,2])

with col2:
    stratify_split = st.checkbox(
        "Stratify sur la target",
        value=False,
        help="Use it only on classify strategy to maintain equal distribution between the categories"
    )

with col1:
    if st.button("Split train/test"):
        if st.session_state.df is not None and target:  # au moins target rempli et dataframe chargé
            if st.session_state.target not in st.session_state.df.columns:
                st.error(f"La colonne '{target}' n'existe pas dans le dataframe")
            else:
                X_train, X_test, y_train, y_test = he.split(
                    st.session_state.df,
                    st.session_state.target,
                    tuple(st.session_state.drop_col),
                    stratify=stratify_split
                )

                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test

                st.success("Train/Test split effectué !")
                st.write(f"X_train : {X_train.shape}, X_test : {X_test.shape}")
                st.write(f"y_train : {len(y_train)}, y_test : {len(y_test)}")

    
model_type = st.sidebar.selectbox(
    "Model Type", ("Classifier","Regressor"), 
    key="model_type"
)

with st.sidebar.container():
    if model_type == "Classifier":
        selected_model = st.selectbox(
            "Choose Classifier",
            ("--Choose your Classifier--","Random Forest","Gradient Boost","XGBoost"),
            key="classifier_name"
        )

        MODEL_TYPE_UI = mc.get_classifier_instances()
        perf_options = ("Confusion matrix", "ROC Curve", "Precision-Recall curve")
    else:
        selected_model = st.selectbox(
            "Choose Regressor",
            ("--Choose your Regressor--","Random Forest","Gradient Boost","XGBoost"),
            key="regressor_name"
        )

        MODEL_TYPE_UI = mr.get_regressor_instances()
        perf_options = ("Predicted vs Actual", "Residual plot", "Residuals distribution")


model_ui = MODEL_TYPE_UI.get(selected_model)
if model_ui:
    params = model_ui.sidebar_inputs()

    st.write("Selected parameters:", params)

        
    perf_graphs = st.sidebar.multiselect(
        "Choose your ML performance graphs",
        perf_options,
        key="perf_graphs"
    )

    if st.button("Train model"):
        if st.session_state.X_train is None:
            st.warning("Please split the data first")
    
            
        with st.spinner("Training model... Please wait ⏳"):
            st.subheader(f"{selected_model} {model_type} Results")
            model = model_ui.build_model()
            model.fit(st.session_state.X_train, st.session_state.y_train)

            # Prediction 
            st.session_state.y_pred = model.predict(st.session_state.X_test)
            try :
                st.session_state.y_proba = model.predict_proba(st.session_state.X_test)[:, 1]
            except AttributeError:
                st.session_state.y_proba = ""

            pr.metrics_display(model_type, model, st.session_state.y_test, st.session_state.y_pred, st.session_state.y_proba, perf_graphs)

