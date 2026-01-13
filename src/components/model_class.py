import streamlit as st
from abc import ABC, abstractmethod
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier


class BaseClassifierUI(ABC):
    name = None
    parameter_schema = {}

    def sidebar_inputs(self):
        st.sidebar.subheader(f"{self.name} parameters")

        for param, cfg in self.parameter_schema.items():
            key = f"{self.name}_{param}"
            label = cfg.get("label", param)
            widget_type = cfg["type"]

            if widget_type == "number":
                st.sidebar.number_input(
                    label,
                    min_value=cfg.get("min"),
                    max_value=cfg.get("max"),
                    value=cfg.get("default"),
                    step=cfg.get("step", 1),
                    key=key
                )

            elif widget_type == "slider":
                st.sidebar.slider(
                    label,
                    cfg["min"],
                    cfg["max"],
                    cfg["default"],
                    key=key
                )

            elif widget_type == "select":
                st.sidebar.selectbox(
                    label,
                    cfg["options"],
                    index=cfg["options"].index(cfg["default"]),
                    key=key
                )

            elif widget_type == "radio":
                st.sidebar.radio(
                    label,
                    cfg["options"],
                    index=cfg["options"].index(cfg["default"]),
                    key=key
                )

        return self.get_params()

    def get_params(self):
        """Read parameters from session_state"""
        return {
            param: st.session_state[f"{self.name}_{param}"]
            for param in self.parameter_schema
        }

    @abstractmethod
    def build_model(self):
        pass



class RandomForestUI(BaseClassifierUI):
    name = "Random Forest"

    parameter_schema = {
        "n_estimators": {
            "type": "number",
            "label": "Number of trees",
            "min": 50,
            "max": 500,
            "default": 100,
            "step": 10
        },
        "max_depth": {
            "type": "number",
            "label": "Max depth",
            "min": 1,
            "max": 20,
            "default": 5
        },
        "min_samples_split": {
            "type": "number",
            "label": "Min samples split",
            "min": 2,
            "max": 10,
            "default": 2
        },
        "bootstrap": {
            "type": "radio",
            "label": "Bootstrap samples?",
            "options": [True, False],
            "default": True
        }
    }

    def build_model(self):
        return RandomForestClassifier(**self.get_params())
    

class GradientBoostUI(BaseClassifierUI):
    name = "Gradient Boost"

    parameter_schema = {
        "n_estimators": {
            "type": "number",
            "label": "Number of trees",
            "min": 50,
            "max": 500,
            "default": 100
        },
        "learning_rate": {
            "type": "slider",
            "label": "Learning rate",
            "min": 0.01,
            "max": 0.5,
            "default": 0.1
        },
        "max_depth": {
            "type": "number",
            "label": "Max depth",
            "min": 1,
            "max": 15,
            "default": 6
        }
    }

    def build_model(self):
        return GradientBoostingClassifier(**self.get_params())



class XGBoostUI(BaseClassifierUI):
    name = "XGBoost"

    parameter_schema = {
        "n_estimators": {
            "type": "number",
            "label": "Number of trees",
            "min": 50,
            "max": 500,
            "default": 100
        },
        "learning_rate": {
            "type": "slider",
            "label": "Learning rate",
            "min": 0.01,
            "max": 0.5,
            "default": 0.1
        },
        "max_depth": {
            "type": "number",
            "label": "Max depth",
            "min": 1,
            "max": 15,
            "default": 6
        }
    }

    def build_model(self):
        return XGBClassifier(**self.get_params())
    

@st.cache_resource
def get_classifier_instances():
    return {
        cls.name: cls()
        for cls in BaseClassifierUI.__subclasses__()
    }
