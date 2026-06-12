import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.figure_factory as ff

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

st.set_page_config(
    page_title="MediAnalyze",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

DISCLAIMER = """
**Educational disclaimer:** This app is for classroom demonstration only. It is not a medical diagnosis tool and should not be used for clinical or treatment decisions.
"""

DATASET_DESCRIPTION = """
The app uses the Breast Cancer Wisconsin Diagnostic Dataset. The features are measurements computed from digitized images of breast mass cell nuclei. The target label classifies samples as benign or malignant.
"""

MODEL_OPTIONS = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Support Vector Machine",
    "K-Nearest Neighbors",
]

IMPLEMENTED_METHODS = {
    "Exploratory analysis": "dataset preview, missing-value summary, class distribution, scatter plots, and correlation heatmap",
    "PCA": "standardized Principal Component Analysis with explained variance",
    "Feature selection": "ANOVA F-test, mutual information, and Random Forest feature importance",
    "Classification": "Logistic Regression, Decision Tree, Random Forest, Support Vector Machine, and K-Nearest Neighbors",
    "Prediction simulator": "interactive sample, median-value, and manual-slider prediction modes",
}

# -----------------------------
# Data utilities
# -----------------------------
@st.cache_data
def load_sample_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["diagnosis"] = pd.Series(data.target).map({0: "malignant", 1: "benign"})
    return df, list(data.feature_names), "diagnosis"


def encode_target_series(y_raw):
    """Encode target labels while preserving clear class names for the UI."""
    normalized = y_raw.astype(str).str.strip().str.lower()
    unique_normalized = set(normalized.dropna().unique())

    if unique_normalized and unique_normalized.issubset({"malignant", "benign"}):
        y = normalized.map({"malignant": 0, "benign": 1}).to_numpy()
        class_names = {0: "Malignant", 1: "Benign"}
        positive_class = 0
        positive_class_name = "Malignant"
    else:
        if pd.api.types.is_numeric_dtype(y_raw):
            categories = sorted(y_raw.dropna().unique().tolist())
        else:
            categories = sorted(y_raw.dropna().unique().tolist(), key=lambda value: str(value))
        y = pd.Categorical(y_raw, categories=categories).codes
        class_names = {idx: str(label) for idx, label in enumerate(categories)}
        positive_class = None
        positive_class_name = None

    target_info = {
        "class_names": class_names,
        "positive_class": positive_class,
        "positive_class_name": positive_class_name,
    }
    return np.array(y), target_info


def get_features_and_target(df, target_col):
    X = df.drop(columns=[target_col])
    y, _ = encode_target_series(df[target_col])
    return X, y


def get_target_info(df, target_col):
    _, target_info = encode_target_series(df[target_col])
    return target_info


def label_name(value, target_info=None):
    if target_info:
        class_names = target_info.get("class_names", {})
        if value in class_names:
            return class_names[value]
        try:
            return class_names[int(value)]
        except (KeyError, TypeError, ValueError):
            pass
    return str(value)


def get_model(model_name, random_state=42):
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=5000, random_state=random_state)
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(random_state=random_state, max_depth=5)
    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=random_state)
    if model_name == "Support Vector Machine":
        return SVC(kernel="rbf", probability=True, random_state=random_state)
    if model_name == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=5)
    return LogisticRegression(max_iter=5000, random_state=random_state)


def can_stratify_target(y):
    _, counts = np.unique(y, return_counts=True)
    return len(counts) > 1 and counts.min() >= 2


def metric_rows(metrics):
    return pd.DataFrame(
        [{"Metric": name, "Value": f"{value:.3f}"} for name, value in metrics.items()]
    )


def train_pipeline(df, target_col, selected_features, model_name, test_size, standardize=True):
    X = df[selected_features]
    _, y = get_features_and_target(df[selected_features + [target_col]], target_col)
    target_info = get_target_info(df[selected_features + [target_col]], target_col)

    if len(np.unique(y)) < 2:
        raise ValueError("The target column must contain at least two classes for classification.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if can_stratify_target(y) else None,
    )

    scaler = StandardScaler() if standardize else None
    if scaler:
        X_train_used = scaler.fit_transform(X_train)
        X_test_used = scaler.transform(X_test)
    else:
        X_train_used = X_train.values
        X_test_used = X_test.values

    model = get_model(model_name)
    model.fit(X_train_used, y_train)
    y_pred = model.predict(X_test_used)
    labels = sorted(np.unique(np.concatenate([y_test, y_pred])).tolist())
    class_names = target_info["class_names"]
    target_names = [label_name(label, target_info) for label in labels]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced accuracy": balanced_accuracy_score(y_test, y_pred),
        "Macro precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "Macro recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "Macro F1-score": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

    positive_class = target_info.get("positive_class")
    if positive_class in labels:
        positive_name = target_info.get("positive_class_name", class_names.get(positive_class, "Positive class"))
        metrics[f"{positive_name} sensitivity"] = recall_score(
            y_test, y_pred, pos_label=positive_class, average="binary", zero_division=0
        )
        metrics[f"{positive_name} precision"] = precision_score(
            y_test, y_pred, pos_label=positive_class, average="binary", zero_division=0
        )
        metrics[f"{positive_name} F1-score"] = f1_score(
            y_test, y_pred, pos_label=positive_class, average="binary", zero_division=0
        )

    return {
        "model": model,
        "scaler": scaler,
        "features": selected_features,
        "target_info": target_info,
        "labels": labels,
        "target_names": target_names,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "metrics": metrics,
        "report": classification_report(
            y_test,
            y_pred,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
    }


def rank_features(df, target_col, method, k):
    X, y = get_features_and_target(df, target_col)
    X_scaled = StandardScaler().fit_transform(X)

    if method == "ANOVA F-test / SelectKBest":
        selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        selector.fit(X_scaled, y)
        scores = selector.scores_
    elif method == "Mutual Information":
        scores = mutual_info_classif(X_scaled, y, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=250, random_state=42)
        model.fit(X_scaled, y)
        scores = model.feature_importances_

    ranking = pd.DataFrame({"Feature": X.columns, "Score": scores})
    ranking = ranking.sort_values("Score", ascending=False).reset_index(drop=True)
    return ranking.head(k), ranking


def build_analysis_context():
    """Create a compact app-context summary for the API explainer."""
    class_distribution = None
    if "df" in globals() and "target_col" in globals():
        class_distribution = df[target_col].value_counts().to_dict()

    context = {
        "app": "MediAnalyze",
        "dataset_rows": int(df.shape[0]) if "df" in globals() else None,
        "dataset_columns": int(df.shape[1]) if "df" in globals() else None,
        "target_column": target_col if "target_col" in globals() else None,
        "number_of_features": len(feature_cols) if "feature_cols" in globals() else None,
        "class_distribution": class_distribution,
        "implemented_methods": IMPLEMENTED_METHODS,
    }
    if "trained_result" in st.session_state:
        context["current_model"] = st.session_state.get("trained_model_name", "trained model")
        context["current_metrics"] = {
            k: round(float(v), 4) for k, v in st.session_state["trained_result"].get("metrics", {}).items()
        }
        context["selected_features"] = st.session_state["trained_result"].get("features", [])[:15]
        context["target_classes"] = st.session_state["trained_result"].get("target_names", [])
    return context


def fallback_explanation(prompt):
    """Offline explanation shown when the local Llama/Ollama service is unavailable."""
    prompt_lower = prompt.lower()
    if "presentation" in prompt_lower or "script" in prompt_lower:
        return """**Demo-safe 5-minute presentation script**

Good day everyone. My project is titled MediAnalyze, an interactive medical dataset analysis web app. The goal is to help students understand a basic machine learning workflow using a public breast cancer diagnostic dataset.

First, the app lets users inspect the dataset, including sample count, numeric features, missing values, class distribution, and feature relationships. Second, it applies PCA, or Principal Component Analysis, to reduce many measurements into fewer summary dimensions for visualization. Third, it uses feature selection methods such as ANOVA F-test, mutual information, and Random Forest importance to identify useful variables.

The model training page lets users train classifiers such as Logistic Regression, Random Forest, Support Vector Machine, Decision Tree, and K-Nearest Neighbors. The app reports accuracy, balanced accuracy, macro F1-score, and malignant sensitivity, which is important because missing malignant cases is clinically serious.

Finally, the prediction simulator shows how feature values affect the model output. This project is for classroom demonstration only. It does not provide medical diagnosis or treatment advice. Thank you."""
    if "summary" in prompt_lower or "project" in prompt_lower or "medianalyze" in prompt_lower:
        return """**Demo-safe project summary**

MediAnalyze is an interactive classroom web app for medical dataset analysis. It uses the Breast Cancer Wisconsin Diagnostic Dataset to demonstrate a complete machine learning workflow: dataset exploration, PCA dimensionality reduction, feature selection, model training, prediction simulation, and beginner-friendly explanation support.

The project is useful because students can see how raw medical measurements become visual patterns, selected features, model metrics, and simulated predictions. The app emphasizes responsible interpretation by reporting class-aware metrics such as malignant sensitivity and by warning that the tool is not a medical diagnosis system."""
    if "pca" in prompt_lower:
        return """**Offline fallback explanation**

PCA, or Principal Component Analysis, reduces many medical measurements into a smaller number of summary dimensions called principal components. In this app, PCA helps visualize whether samples in the dataset form meaningful patterns. If the benign and malignant cases appear separated in the PCA plot, it suggests that the original features contain useful information for classification.

This explanation is generated locally because the local Llama/Ollama service is unavailable. This app is for classroom demonstration only and should not be used for medical diagnosis."""
    if "feature" in prompt_lower:
        return """**Offline fallback explanation**

Feature selection identifies which variables are most useful for predicting the target class. In this app, feature selection can rank measurements such as radius, perimeter, area, texture, smoothness, or concavity based on their usefulness for classification. This helps simplify the dataset, reduce noise, and make the model easier to explain.

This explanation is generated locally because the local Llama/Ollama service is unavailable. This app is for classroom demonstration only and should not be used for medical diagnosis."""
    if "metric" in prompt_lower or "accuracy" in prompt_lower or "precision" in prompt_lower or "recall" in prompt_lower:
        return """**Offline fallback explanation**

Model metrics describe how well the classifier performed. Accuracy shows the overall proportion of correct predictions. Precision shows how many predicted positive cases were actually positive. Recall shows how many actual positive cases were correctly detected. The F1-score balances precision and recall. The confusion matrix shows correct and incorrect predictions by class.

For the built-in breast cancer dataset, this app also highlights malignant sensitivity. That means: among actual malignant cases, how many did the model correctly identify as malignant? This is important to discuss because missed malignant cases are clinically serious.

This explanation is generated locally because the local Llama/Ollama service is unavailable. This app is for classroom demonstration only and should not be used for medical diagnosis."""
    return """**Offline fallback explanation**

MediAnalyze is an interactive classroom web app for medical dataset analysis. It allows users to explore a dataset, run PCA, select important features, train classification models, simulate predictions, and generate explanations. The built-in dataset is included so the app can be tested immediately, while CSV upload makes it more flexible for other medical or biological datasets.

This explanation is generated locally because the local Llama/Ollama service is unavailable. This app is for classroom demonstration only and should not be used for medical diagnosis."""


def llama_explain(prompt, model_name="llama3.2", ollama_url="http://localhost:11434/api/chat", include_context=True):
    """Call a locally running Llama model through Ollama REST API.

    This avoids external cloud API keys and quota issues. The user must have Ollama
    running locally and the selected model pulled on the machine.
    """

    context_text = ""
    if include_context:
        context_text = f"\n\nCurrent app context as JSON:\n{json.dumps(build_analysis_context(), indent=2)}"

    full_prompt = f"""You are an educational medical data science explainer.
Explain clearly for a beginner student.
Do not claim that the app gives real medical diagnosis.
Always include a brief reminder that this is for classroom demonstration only.
Only describe features and methods that are actually implemented in the app.
Do not invent methods, results, citations, placeholders, or future features.
If a value is not available in the context, say that it is not shown in the current app session.

User request:
{prompt}
{context_text}
"""

    payload = {
        "model": model_name.strip() or "llama3.2",
        "messages": [
            {"role": "system", "content": "You explain medical data science methods for classroom projects. Never provide medical diagnosis."},
            {"role": "user", "content": full_prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.25},
    }

    try:
        timeout_seconds = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "8"))
        response = requests.post(ollama_url.strip(), json=payload, timeout=timeout_seconds)
        response.raise_for_status()
        data = response.json()
        if "message" in data and "content" in data["message"]:
            return data["message"]["content"]
        if "response" in data:
            return data["response"]
        return "The local Llama response had an unexpected format.\n\n" + fallback_explanation(prompt)
    except requests.ConnectionError:
        return (
            "Local Llama could not be reached. Please make sure Ollama is installed and running, then run `ollama pull llama3.2`.\n\n"
            + fallback_explanation(prompt)
        )
    except requests.Timeout:
        return (
            "Local Llama took too long to respond, so the app used the demo-safe offline explanation instead.\n\n"
            + fallback_explanation(prompt)
        )
    except requests.HTTPError:
        details = ""
        try:
            details = response.json().get("error", response.text[:300])
        except Exception:
            details = response.text[:300]
        return f"AI explanation could not be generated because Ollama returned an error. Details: {details}\n\n" + fallback_explanation(prompt)
    except Exception as exc:
        return f"AI explanation could not be generated because of a connection or app error. Details: {exc}\n\n" + fallback_explanation(prompt)


def test_llama_api(model_name="llama3.2", ollama_url="http://localhost:11434/api/chat"):
    """Small local Llama/Ollama smoke test shown inside the app."""
    answer = llama_explain(
        model_name=model_name,
        ollama_url=ollama_url,
        include_context=False,
        prompt="Reply with one short sentence confirming that the MediAnalyze local Llama explainer is connected.",
    )
    return answer


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🧬 MediAnalyze")
st.sidebar.caption("Interactive Medical Dataset Analysis App")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Demo Guide",
        "Dataset Explorer",
        "PCA Analysis",
        "Feature Selection",
        "Model Training",
        "Prediction Simulator",
        "AI Explainer",
        "About & Disclaimer",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Dataset Source")
data_mode = st.sidebar.radio("Choose data", ["Built-in Breast Cancer Dataset", "Upload CSV"], index=0)

sample_df, sample_features, sample_target = load_sample_data()

if data_mode == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        possible_targets = list(df.columns)
        target_col = st.sidebar.selectbox("Choose target column", possible_targets, index=len(possible_targets) - 1)
        numeric_cols = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) == 0:
            st.sidebar.error("Please upload a dataset with numeric feature columns.")
            df, feature_cols, target_col = sample_df, sample_features, sample_target
        else:
            feature_cols = numeric_cols
            df = df[feature_cols + [target_col]].dropna()
    else:
        st.sidebar.info("No CSV uploaded yet. Using built-in dataset.")
        df, feature_cols, target_col = sample_df, sample_features, sample_target
else:
    df, feature_cols, target_col = sample_df, sample_features, sample_target

dataset_signature = (data_mode, tuple(feature_cols), target_col, df.shape)
if st.session_state.get("dataset_signature") != dataset_signature:
    st.session_state["dataset_signature"] = dataset_signature
    st.session_state.pop("trained_result", None)
    st.session_state.pop("trained_model_name", None)

st.sidebar.divider()
st.sidebar.subheader("Local Llama / Ollama")
llama_model = os.getenv("OLLAMA_MODEL", "llama3.2")
ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
st.sidebar.info(f"Local model fixed to `{llama_model}` through Ollama. The AI Explainer also has demo-safe offline mode.")
st.sidebar.caption("Optional: run `ollama pull llama3.2` and keep Ollama open if you want live local Llama responses.")

# -----------------------------
# Header helper
# -----------------------------
def page_header(title, subtitle=None):
    st.title(title)
    if subtitle:
        st.write(subtitle)
    st.caption("Course-ready interactive app: data exploration, PCA, feature selection, model training, prediction, and AI explanation.")
    st.divider()


# -----------------------------
# Pages
# -----------------------------
if page == "Home":
    page_header("MediAnalyze", "An interactive web app for medical dataset analysis.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Samples", df.shape[0])
    with col2:
        st.metric("Features", len(feature_cols))
    with col3:
        st.metric("Target", target_col)

    st.subheader("Project Concept")
    st.write(
        "MediAnalyze allows users to explore a medical dataset, reduce dimensionality using PCA, identify important features, train classification models, simulate predictions, and generate beginner-friendly explanations through an optional local Llama/Ollama service connection."
    )

    st.subheader("Main App Features")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**Dataset Explorer**\n\nPreview data, inspect missing values, visualize class distribution, and examine feature relationships.")
    with c2:
        st.info("**PCA + Feature Selection**\n\nApply dimensionality reduction and identify the most relevant features for classification.")
    with c3:
        st.info("**Model + Prediction**\n\nTrain ML models and test a prediction simulator for educational demonstration.")

    st.subheader("Suggested Presentation Description")
    st.success(
        "This project demonstrates an interactive medical data analysis app using PCA, feature selection, and classification on a breast cancer diagnostic dataset. It helps students understand how machine learning workflows can support medical data interpretation."
    )
    st.warning(DISCLAIMER)

elif page == "Demo Guide":
    page_header("Demo Guide", "A short presentation path for next week's classroom demo.")

    st.subheader("Recommended 5-Minute Flow")
    demo_steps = pd.DataFrame(
        [
            {"Step": "1", "Page": "Dataset Explorer", "What to show": "569 breast cancer samples, 30 numeric features, and the benign/malignant class distribution."},
            {"Step": "2", "Page": "PCA Analysis", "What to show": "PCA reduces many related measurements into 2D or 3D visual components and explains variance captured."},
            {"Step": "3", "Page": "Feature Selection", "What to show": "Top-ranked measurements such as concave points, perimeter, and radius are useful for distinguishing classes."},
            {"Step": "4", "Page": "Model Training", "What to show": "Train a classifier and interpret accuracy, balanced accuracy, macro F1, and malignant sensitivity."},
            {"Step": "5", "Page": "Prediction Simulator", "What to show": "Use median values or a sample row to demonstrate model output without claiming diagnosis."},
            {"Step": "6", "Page": "AI Explainer", "What to show": "Generate a plain-language project summary or presentation script, then remind the audience to review AI text."},
        ]
    )
    st.dataframe(demo_steps, width="stretch", hide_index=True)

    st.subheader("Professor-Ready Talking Points")
    st.markdown(
        """
        - The project uses **PCA** and **feature selection**, which match common analysis methods taught in class.
        - The medical theme is appropriate because the dataset is public, built into scikit-learn, and does not contain private patient records.
        - The app separates **learning support** from **medical diagnosis** by showing warnings and using cautious language.
        - The most important clinical metric to discuss is **malignant sensitivity**, because missing a malignant case is more serious than many other error types.
        """
    )

    st.subheader("Methods Implemented")
    method_df = pd.DataFrame(
        [{"Method": method, "Implemented as": detail} for method, detail in IMPLEMENTED_METHODS.items()]
    )
    st.dataframe(method_df, width="stretch", hide_index=True)
    st.info("Tip for the live demo: train Logistic Regression first because it is fast, stable, and easy to explain.")

elif page == "Dataset Explorer":
    page_header("Dataset Explorer", DATASET_DESCRIPTION)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), width="stretch")
    with col2:
        st.subheader("Dataset Summary")
        st.write(f"**Rows:** {df.shape[0]}")
        st.write(f"**Columns:** {df.shape[1]}")
        st.write(f"**Feature columns:** {len(feature_cols)}")
        st.write(f"**Target column:** {target_col}")
        st.write(f"**Missing values:** {int(df.isna().sum().sum())}")

    st.subheader("Class Distribution")
    counts = df[target_col].value_counts().reset_index()
    counts.columns = [target_col, "Count"]
    fig = px.bar(counts, x=target_col, y="Count", text="Count", title="Target Class Distribution")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Interactive Feature Relationship")
    col_a, col_b = st.columns(2)
    with col_a:
        x_col = st.selectbox("X-axis feature", feature_cols, index=0)
    with col_b:
        y_col = st.selectbox("Y-axis feature", feature_cols, index=min(1, len(feature_cols)-1))
    fig2 = px.scatter(df, x=x_col, y=y_col, color=target_col, title=f"{x_col} vs {y_col}")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Correlation Heatmap")
    heatmap_features = st.multiselect("Choose features for heatmap", feature_cols, default=feature_cols[:8])
    if len(heatmap_features) >= 2:
        corr = df[heatmap_features].corr().round(2)
        fig3 = px.imshow(corr, text_auto=True, title="Correlation Heatmap")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Choose at least two features to show the heatmap.")

elif page == "PCA Analysis":
    page_header("PCA Analysis", "Explore how dimensionality reduction separates medical sample patterns.")

    col_mode, col_standardize = st.columns([2, 1])
    with col_mode:
        pca_visualization_options = ["2D interactive plot"]
        if len(feature_cols) >= 3:
            pca_visualization_options.append("3D rotatable plot")
        visualization_mode = st.radio(
            "PCA visualization",
            pca_visualization_options,
            horizontal=True,
        )
        if len(feature_cols) < 3:
            st.caption("3D PCA requires at least three numeric features.")
    with col_standardize:
        standardize = st.checkbox("Standardize features before PCA", value=True)

    visible_components = 3 if visualization_mode == "3D rotatable plot" else 2
    max_components = min(10, len(feature_cols))
    n_components = st.slider(
        "Number of PCA components to compute",
        min_value=visible_components,
        max_value=max_components,
        value=visible_components,
    )

    X = df[feature_cols]
    y_labels = df[target_col].astype(str)
    scaler = StandardScaler()
    X_used = scaler.fit_transform(X) if standardize else X.values

    pca = PCA(n_components=n_components, random_state=42)
    pcs = pca.fit_transform(X_used)
    pca_df = pd.DataFrame(pcs, columns=[f"PC{i+1}" for i in range(n_components)])
    pca_df[target_col] = y_labels.values

    c1, c2 = st.columns([2, 1])
    with c1:
        if visualization_mode == "3D rotatable plot":
            fig = px.scatter_3d(
                pca_df,
                x="PC1",
                y="PC2",
                z="PC3",
                color=target_col,
                title="3D PCA Plot",
                hover_data=[target_col],
            )
            fig.update_traces(marker={"size": 4, "opacity": 0.82})
            fig.update_layout(
                scene={
                    "xaxis_title": "PC1",
                    "yaxis_title": "PC2",
                    "zaxis_title": "PC3",
                },
                height=620,
                margin={"l": 0, "r": 0, "t": 45, "b": 0},
            )
            st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
            st.caption("3D view: drag to rotate, scroll to zoom, and use the toolbar to reset the camera.")
        else:
            fig = px.scatter(
                pca_df,
                x="PC1",
                y="PC2",
                color=target_col,
                title="2D PCA Plot",
                hover_data=[target_col],
            )
            fig.update_layout(dragmode="pan")
            st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
            st.caption("2D view: drag to pan, scroll to zoom, and use the toolbar to switch between pan and zoom.")
    with c2:
        st.subheader("Explained Variance")
        variance_df = pd.DataFrame({
            "Component": [f"PC{i+1}" for i in range(n_components)],
            "Explained Variance Ratio": pca.explained_variance_ratio_,
        })
        st.dataframe(variance_df, width="stretch")
        visible_variance = pca.explained_variance_ratio_[:visible_components].sum()
        st.metric(
            f"Variance shown in {visible_components}D plot",
            f"{visible_variance*100:.2f}%",
        )
        st.metric("Total variance computed", f"{pca.explained_variance_ratio_.sum()*100:.2f}%")

    fig2 = px.bar(
        variance_df,
        x="Component",
        y="Explained Variance Ratio",
        title="Explained Variance by Principal Component",
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Beginner Interpretation")
    if visualization_mode == "3D rotatable plot":
        st.write(
            "PCA converts the original medical measurements into principal components. The 3D view uses PC1, PC2, and PC3, so it can show more of the dataset's variation than the 2D view while still being a simplified summary."
        )
    else:
        st.write(
            "PCA converts many related medical measurements into fewer principal components. The 2D view uses PC1 and PC2, so it is useful for seeing patterns, but it only shows the variance captured by those two components."
        )

elif page == "Feature Selection":
    page_header("Feature Selection", "Identify which features contribute most to classification.")

    method = st.selectbox(
        "Feature selection method",
        ["ANOVA F-test / SelectKBest", "Mutual Information", "Random Forest Importance"],
    )
    k = st.slider("Number of top features", min_value=3, max_value=len(feature_cols), value=min(10, len(feature_cols)))

    top_features, all_ranking = rank_features(df[feature_cols + [target_col]], target_col, method, k)
    st.subheader("Top Selected Features")
    st.dataframe(top_features, width="stretch")

    fig = px.bar(top_features.sort_values("Score"), x="Score", y="Feature", orientation="h", title="Selected Feature Scores")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Interpretation")
    selected_text = ", ".join(top_features["Feature"].head(5).tolist())
    st.write(
        f"Using **{method}**, the app identified features such as **{selected_text}** as among the most relevant variables for distinguishing the target classes."
    )

elif page == "Model Training":
    page_header("Model Training", "Train and compare classification models for medical data interpretation.")

    col1, col2, col3 = st.columns(3)
    with col1:
        model_name = st.selectbox("Choose model", MODEL_OPTIONS)
    with col2:
        test_size = st.slider("Test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    with col3:
        standardize = st.checkbox("Standardize features", value=True)

    recommended_count = min(10, len(feature_cols))
    recommended_features = rank_features(
        df[feature_cols + [target_col]],
        target_col,
        "Random Forest Importance",
        recommended_count,
    )[0]["Feature"].tolist()

    feature_mode = st.radio(
        "Feature set",
        ["Recommended top features", "All features", "Manual selection"],
        horizontal=True,
    )

    if feature_mode == "Recommended top features":
        selected_features = recommended_features
        st.caption(f"Using {len(selected_features)} recommended features ranked by Random Forest importance.")
        st.write(", ".join(selected_features))
    elif feature_mode == "All features":
        selected_features = feature_cols[:]
        st.caption(f"Using all {len(selected_features)} numeric features.")
    else:
        selected_features = st.multiselect(
            "Choose features for training",
            feature_cols,
            default=recommended_features,
        )

    if len(selected_features) < 2:
        st.error("Please select at least two features.")
    else:
        train_col, compare_col = st.columns([1, 1])
        with train_col:
            if st.button("Train Model", type="primary"):
                try:
                    result = train_pipeline(df, target_col, selected_features, model_name, test_size, standardize)
                    st.session_state["trained_result"] = result
                    st.session_state["trained_model_name"] = model_name
                    st.success(f"{model_name} trained successfully.")
                except ValueError as exc:
                    st.error(str(exc))
        with compare_col:
            if st.button("Compare All Models"):
                comparison_rows = []
                try:
                    for candidate_model in MODEL_OPTIONS:
                        candidate = train_pipeline(df, target_col, selected_features, candidate_model, test_size, standardize)
                        comparison_rows.append(
                            {
                                "Model": candidate_model,
                                "Accuracy": round(candidate["metrics"]["Accuracy"], 3),
                                "Balanced accuracy": round(candidate["metrics"]["Balanced accuracy"], 3),
                                "Macro F1-score": round(candidate["metrics"]["Macro F1-score"], 3),
                            }
                        )
                    st.session_state["model_comparison"] = pd.DataFrame(comparison_rows)
                except ValueError as exc:
                    st.error(str(exc))

        if "model_comparison" in st.session_state:
            st.subheader("Model Comparison")
            st.dataframe(st.session_state["model_comparison"], width="stretch", hide_index=True)

        if "trained_result" in st.session_state:
            result = st.session_state["trained_result"]
            st.subheader("Model Performance")

            metrics = result["metrics"]
            target_info = result.get("target_info", {})
            positive_name = target_info.get("positive_class_name")
            sensitivity_key = f"{positive_name} sensitivity" if positive_name else "Macro recall"
            primary_keys = ["Accuracy", "Balanced accuracy", sensitivity_key, "Macro F1-score"]
            metric_cols = st.columns(len(primary_keys))
            for col, key in zip(metric_cols, primary_keys):
                col.metric(key, f"{metrics[key]:.3f}")

            if positive_name:
                st.caption(f"For this built-in dataset, **{positive_name}** is treated as the clinically important positive class.")
            st.dataframe(metric_rows(metrics), width="stretch", hide_index=True)

            matrix_labels = result["labels"]
            matrix_names = result["target_names"]
            cm = confusion_matrix(result["y_test"], result["y_pred"], labels=matrix_labels)
            fig = ff.create_annotated_heatmap(
                z=cm,
                x=[f"Predicted {name}" for name in matrix_names],
                y=[f"Actual {name}" for name in matrix_names],
                colorscale="Blues",
                showscale=True,
            )
            fig.update_layout(title="Confusion Matrix")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Classification Report")
            report_df = pd.DataFrame(result["report"]).transpose()
            st.dataframe(report_df, width="stretch")

            st.info("The trained model is saved in the current app session and can be used in the Prediction Simulator page.")

elif page == "Prediction Simulator":
    page_header("Prediction Simulator", "Input sample values and simulate a model prediction.")
    st.warning(DISCLAIMER)

    if "trained_result" not in st.session_state:
        st.info("No trained model found yet. A default Logistic Regression model using all features will be trained for the simulator.")
        try:
            st.session_state["trained_result"] = train_pipeline(
                df, target_col, feature_cols, "Logistic Regression", 0.2, True
            )
            st.session_state["trained_model_name"] = "Logistic Regression"
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    result = st.session_state["trained_result"]
    active_features = result["features"]

    st.write(f"**Current model:** {st.session_state.get('trained_model_name', 'Model')} using **{len(active_features)}** feature(s).")

    st.subheader("Choose Input Mode")
    input_mode = st.radio("Input mode", ["Use median values", "Use sample from dataset", "Manual sliders"], horizontal=True)

    if input_mode == "Use sample from dataset":
        sample_index = st.slider("Choose dataset row", 0, len(df) - 1, 0)
        input_values = df.loc[sample_index, active_features].to_dict()
        st.dataframe(pd.DataFrame([input_values]), width="stretch")
    elif input_mode == "Use median values":
        input_values = df[active_features].median().to_dict()
        st.dataframe(pd.DataFrame([input_values]), width="stretch")
    else:
        input_values = {}
        cols = st.columns(2)
        for i, feature in enumerate(active_features):
            series = df[feature]
            with cols[i % 2]:
                input_values[feature] = st.slider(
                    feature,
                    float(series.min()),
                    float(series.max()),
                    float(series.median()),
                )

    if st.button("Predict", type="primary"):
        input_df = pd.DataFrame([input_values])[active_features]
        if result["scaler"] is not None:
            input_used = result["scaler"].transform(input_df)
        else:
            input_used = input_df.values

        pred = result["model"].predict(input_used)[0]
        proba = None
        if hasattr(result["model"], "predict_proba"):
            proba = result["model"].predict_proba(input_used)[0]

        st.subheader("Prediction Result")
        target_info = result.get("target_info", {})
        st.success(f"Predicted class: **{label_name(pred, target_info)}**")
        if proba is not None:
            confidence = float(np.max(proba)) * 100
            st.metric("Model confidence", f"{confidence:.2f}%")
            probability_classes = [
                label_name(class_value, target_info) for class_value in result["model"].classes_
            ]
            prob_df = pd.DataFrame({
                "Class": probability_classes,
                "Probability": proba,
            })
            fig = px.bar(prob_df, x="Class", y="Probability", title="Prediction Probability")
            st.plotly_chart(fig, use_container_width=True)

        st.caption("This simulator demonstrates how a trained model responds to feature values. It is not a diagnostic system.")

elif page == "AI Explainer":
    page_header("AI Explainer", "Use the local Llama/Ollama service to explain analysis outputs in beginner-friendly language.")

    st.info(
        "This page can explain PCA, feature selection, model metrics, prediction results, or prepare a short presentation script. Demo-safe mode works even when Ollama is not running."
    )

    col_api1, col_api2 = st.columns([2, 1])
    with col_api1:
        st.write(f"**Selected local model:** `{llama_model}`")
        st.caption(f"Ollama endpoint: `{ollama_url}`")
    with col_api2:
        if st.button("Test Llama Connection"):
            with st.spinner("Testing local Llama through Ollama..."):
                test_answer = test_llama_api(llama_model, ollama_url)
            st.write(test_answer)

    explanation_type = st.selectbox(
        "Choose AI task",
        [
            "Generate project summary",
            "Explain PCA in this project",
            "Explain feature selection in this project",
            "Explain current model metrics",
            "Explain benign vs malignant in simple terms",
            "Create 5-minute presentation script",
            "Custom question",
        ],
    )

    metrics_text = "No model has been trained in this session yet."
    if "trained_result" in st.session_state:
        metrics_text = json.dumps(
            {k: round(float(v), 4) for k, v in st.session_state["trained_result"]["metrics"].items()},
            indent=2,
        )

    default_prompts = {
        "Generate project summary": "Write a polished project summary for MediAnalyze. Only mention implemented features: dataset upload, built-in breast cancer dataset, PCA, ANOVA/mutual information/Random Forest feature selection, model training, prediction simulation, and explanation support.",
        "Explain PCA in this project": "Explain PCA in the context of this app and the medical dataset being analyzed. Explain dimensionality reduction, explained variance, and the 2D PCA plot in simple terms.",
        "Explain feature selection in this project": "Explain feature selection in this app. Discuss why selecting important features can help simplify medical dataset analysis and model training.",
        "Explain current model metrics": f"Explain these model metrics from the current app session: {metrics_text}. Explain accuracy, balanced accuracy, macro F1-score, malignant sensitivity when available, and the confusion matrix in simple language.",
        "Explain benign vs malignant in simple terms": "Explain the difference between benign and malignant tumors in simple educational language. Add a caution that this app is not for medical diagnosis.",
        "Create 5-minute presentation script": "Create a concise 5-minute presentation script for this project. Include introduction, problem, dataset, methods, app features, sample result explanation, limitation, and closing.",
        "Custom question": "Type your own question about the dataset, PCA, feature selection, model result, or medical terms.",
    }

    prompt = st.text_area("Explanation prompt", value=default_prompts[explanation_type], height=180)

    include_context = st.checkbox("Include current app context in the Llama prompt", value=True)
    demo_safe_mode = st.checkbox("Use demo-safe offline explanation", value=True)

    with st.expander("View context that can be sent to Llama"):
        st.json(build_analysis_context())

    if st.button("Generate Explanation", type="primary"):
        if demo_safe_mode:
            answer = fallback_explanation(prompt)
        else:
            with st.spinner("Generating explanation using local Llama/Ollama service..."):
                answer = llama_explain(prompt, model_name=llama_model, ollama_url=ollama_url, include_context=include_context)
        st.subheader("Generated Explanation")
        st.write(answer)
        st.caption("Review AI-generated content before using it in academic submissions or presentations.")

    st.warning("Do not upload private patient data or sensitive medical records to this classroom prototype.")


elif page == "About & Disclaimer":
    page_header("About & Disclaimer")

    st.subheader("About the App")
    st.write(
        "MediAnalyze is a course project prototype that demonstrates how medical datasets can be analyzed using common machine learning workflows. It is designed for interactive learning rather than clinical deployment."
    )

    st.subheader("Methods Included")
    st.markdown(
        """
        - Exploratory data analysis
        - PCA dimensionality reduction
        - Feature selection
        - Classification model training
        - Prediction simulation
        - Optional local Llama-based AI explanation
        """
    )

    st.subheader("Medical and Ethical Disclaimer")
    st.warning(DISCLAIMER)

    st.subheader("Suggested Basic Requirement Description")
    st.success(
        "I developed and uploaded an interactive medical dataset analysis app. The app allows users to explore a breast cancer diagnostic dataset, apply PCA and feature selection, train classification models, simulate predictions, and generate optional local Llama-assisted explanations."
    )
