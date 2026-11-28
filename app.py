import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Page Configuration
st.set_page_config(
    page_title="Iris Flower Classification Studio",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean, non-technical user-friendly UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #4B0082;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #6A0DAD;
    }
    </style>
""", unsafe_allow_html=True)

SPECIES_MAP = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}

FEATURE_COLS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

@st.cache_data
def get_default_iris_data():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    return df

# Sidebar: Data Upload & Settings
with st.sidebar:
    st.header("1. Upload Your Dataset")
    st.write("Upload a CSV file formatted like the Iris dataset, or use the built-in sample dataset to explore.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    use_sample = st.checkbox("Use built-in Iris sample dataset", value=(uploaded_file is None))
    
    st.divider()
    st.header("2. Training Settings")
    test_size = st.slider(
        "Test Set Size (%)",
        min_value=10,
        max_value=50,
        value=33,
        step=1,
        help="Percentage of data reserved for testing model performance (default: 33%)."
    ) / 100.0
    random_state = st.number_input("Random Seed", value=42, step=1)
    
    st.divider()
    st.header("3. Model Hyperparameters")
    dt_max_depth = st.slider("Decision Tree Max Depth", min_value=1, max_value=15, value=7)
    knn_neighbors = st.slider("KNN Number of Neighbors (K)", min_value=1, max_value=15, value=5)
    use_scaling = st.checkbox("Apply StandardScaler (for Logistic Regression & KNN)", value=True)

# Main Title
st.markdown('<div class="main-header">🌸 Iris Classification Interactive App</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">No coding required — upload your dataset, explore insights, train 3 machine learning models, and predict flower species in a few clicks.</div>',
    unsafe_allow_html=True
)

# Load Data
df = None
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Custom CSV uploaded successfully!")
    except Exception as e:
        st.error(f"Error reading uploaded file: {e}")
elif use_sample:
    df = get_default_iris_data()
    st.sidebar.info("Using built-in Iris dataset (150 samples).")

if df is None:
    st.info("👈 Please upload a CSV file or check **Use built-in Iris sample dataset** in the sidebar to begin.")
    st.stop()

# Validate columns
if df.shape[1] < 2:
    st.error("The uploaded dataset must have at least one feature column and one target column.")
    st.stop()

# Handle missing values automatically with notification
missing_counts = df.isnull().sum()
total_missing = int(missing_counts.sum())
if total_missing > 0:
    st.warning(f"Detected {total_missing} missing value(s). Dropping rows with missing values automatically...")
    df_clean = df.dropna().reset_index(drop=True)
else:
    df_clean = df.copy()

# Identify features and target (matching notebook: X = df.iloc[:, :-1], y = df.iloc[:, -1])
X = df_clean.iloc[:, :-1]
y = df_clean.iloc[:, -1]
feature_names = list(X.columns)
target_name = y.name

# Map target labels for display if standard 0, 1, 2
unique_targets = sorted(y.unique())
if set(unique_targets).issubset({0, 1, 2}):
    label_names = {k: SPECIES_MAP[k] for k in unique_targets}
else:
    label_names = {k: str(k) for k in unique_targets}

# Train/Test Split
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state), stratify=y if len(unique_targets) > 1 else None
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state)
    )

# Feature Scaling for Logistic Regression & KNN
scaler = StandardScaler()
if use_scaling:
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
else:
    X_train_scaled = X_train.values
    X_test_scaled = X_test.values

# Train the 3 Algorithms
models = {}

# 1. Decision Tree (exact notebook parameters: criterion="entropy", max_depth=7, random_state=0)
dt_model = DecisionTreeClassifier(criterion="entropy", max_depth=dt_max_depth, random_state=0)
dt_model.fit(X_train, y_train)
models["Decision Tree"] = {
    "model": dt_model,
    "scaled": False,
    "y_pred": dt_model.predict(X_test)
}

# 2. Logistic Regression
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
models["Logistic Regression"] = {
    "model": lr_model,
    "scaled": use_scaling,
    "y_pred": lr_model.predict(X_test_scaled)
}

# 3. K-Nearest Neighbors (KNN)
knn_model = KNeighborsClassifier(n_neighbors=knn_neighbors)
knn_model.fit(X_train_scaled, y_train)
models["K-Nearest Neighbors (KNN)"] = {
    "model": knn_model,
    "scaled": use_scaling,
    "y_pred": knn_model.predict(X_test_scaled)
}

# Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Data Overview & EDA",
    "🤖 Model Training & Evaluation",
    "🔮 Single Flower Prediction",
    "📁 Batch Prediction (Upload CSV)"
])

# ==========================================
# TAB 1: Data Overview & EDA
# ==========================================
with tab1:
    st.subheader("Dataset Preview & Quality Check")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Samples", len(df_clean))
    col2.metric("Number of Features", len(feature_names))
    col3.metric("Target Classes", len(unique_targets))
    col4.metric("Missing Values", total_missing)

    with st.expander("View Raw Data (First 10 Rows)", expanded=True):
        st.dataframe(df_clean.head(10), use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Statistical Summary")
        st.dataframe(df_clean.describe().round(2), use_container_width=True)

    with col_right:
        st.subheader("Class Distribution")
        class_counts = y.map(label_names).value_counts().reset_index()
        class_counts.columns = ["Species / Class", "Count"]
        st.dataframe(class_counts, use_container_width=True)

        fig_bar, ax_bar = plt.subplots(figsize=(6, 3.2))
        sns.barplot(data=class_counts, x="Species / Class", y="Count", palette="viridis", ax=ax_bar)
        ax_bar.set_title("Target Species Count")
        ax_bar.set_ylabel("Number of Samples")
        ax_bar.set_xlabel("")
        st.pyplot(fig_bar)

    st.subheader("Feature Correlation Matrix")
    numeric_features = X.select_dtypes(include=[np.number])
    if not numeric_features.empty:
        fig_corr, ax_corr = plt.subplots(figsize=(7, 4.5))
        corr = numeric_features.corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="viridis", ax=ax_corr)
        ax_corr.set_title("Feature Correlation Heatmap")
        st.pyplot(fig_corr)

# ==========================================
# TAB 2: Model Training & Evaluation
# ==========================================
with tab2:
    st.subheader("Performance Comparison Across All 3 Algorithms")
    st.write(f"Trained on **{len(X_train)}** samples and tested on **{len(X_test)}** samples.")

    metrics_rows = []
    for name, info in models.items():
        y_pred = info["y_pred"]
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        metrics_rows.append({
            "Algorithm": name,
            "Accuracy (%)": round(acc * 100, 2),
            "Precision (%)": round(prec * 100, 2),
            "Recall (%)": round(rec * 100, 2)
        })

    metrics_df = pd.DataFrame(metrics_rows)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # Best Model Highlight
    best_row = metrics_df.loc[metrics_df["Accuracy (%)"].idxmax()]
    st.success(f"🏆 Top Performing Model on Test Set: **{best_row['Algorithm']}** with **{best_row['Accuracy (%)']}%** accuracy.")

    st.divider()
    st.subheader("Confusion Matrices")
    cm_cols = st.columns(3)
    display_labels = [label_names[c] for c in unique_targets]

    for idx, (name, info) in enumerate(models.items()):
        with cm_cols[idx]:
            cm = confusion_matrix(y_test, info["y_pred"], labels=unique_targets)
            fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.8))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=display_labels, yticklabels=display_labels, ax=ax_cm
            )
            ax_cm.set_title(name, fontsize=11, fontweight="bold")
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            plt.xticks(rotation=25, ha="right")
            plt.yticks(rotation=0)
            st.pyplot(fig_cm)

    st.divider()
    st.subheader("Decision Tree Visualization")
    with st.expander("Show Decision Tree Structure", expanded=True):
        fig_tree, ax_tree = plt.subplots(figsize=(14, 7))
        plot_tree(
            dt_model,
            feature_names=feature_names,
            class_names=display_labels,
            filled=True,
            rounded=True,
            fontsize=9,
            ax=ax_tree
        )
        st.pyplot(fig_tree)

# ==========================================
# TAB 3: Single Flower Prediction
# ==========================================
with tab3:
    st.subheader("Predict Species for a New Sample")
    st.write("Adjust the flower measurements below and click **Predict Species** to get predictions from all 3 algorithms.")

    input_values = {}
    cols = st.columns(len(feature_names))
    for i, col_name in enumerate(feature_names):
        col_min = float(X[col_name].min())
        col_max = float(X[col_name].max())
        col_mean = float(X[col_name].mean())
        with cols[i]:
            input_values[col_name] = st.number_input(
                label=col_name,
                min_value=max(0.0, round(col_min - 2.0, 2)),
                max_value=round(col_max + 2.0, 2),
                value=round(col_mean, 2),
                step=0.1
            )

    if st.button("🔍 Predict Species", type="primary"):
        sample_df = pd.DataFrame([input_values])
        sample_scaled = scaler.transform(sample_df) if use_scaling else sample_df.values

        st.markdown("### Prediction Results")
        pred_cols = st.columns(3)

        for idx, (name, info) in enumerate(models.items()):
            model_obj = info["model"]
            sample_input = sample_scaled if info["scaled"] else sample_df
            pred_class = model_obj.predict(sample_input)[0]
            pred_label = label_names.get(pred_class, str(pred_class))

            with pred_cols[idx]:
                st.markdown(f"""
                <div class="metric-card">
                    <h4>{name}</h4>
                    <p style="font-size: 1.3rem; font-weight: bold; color: #4B0082;">{pred_label}</p>
                    <p style="font-size: 0.85rem; color: #666;">Class Code: {pred_class}</p>
                </div>
                """, unsafe_allow_html=True)

                if hasattr(model_obj, "predict_proba"):
                    probs = model_obj.predict_proba(sample_input)[0]
                    prob_df = pd.DataFrame({
                        "Species": [label_names[c] for c in model_obj.classes_],
                        "Confidence (%)": np.round(probs * 100, 1)
                    })
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)

# ==========================================
# TAB 4: Batch Prediction (Upload CSV)
# ==========================================
with tab4:
    st.subheader("Predict on Multiple New Samples (Batch CSV)")
    st.write(f"Upload a CSV file containing the feature columns: `{', '.join(feature_names)}`")

    # Provide downloadable template CSV
    template_csv = X.head(5).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Sample Input CSV Template",
        data=template_csv,
        file_name="new_iris_samples_template.csv",
        mime="text/csv"
    )

    batch_file = st.file_uploader("Upload New Samples CSV for Prediction", type=["csv"], key="batch_uploader")
    if batch_file is not None:
        try:
            new_data = pd.read_csv(batch_file)
            missing_feat = [f for f in feature_names if f not in new_data.columns]
            if missing_feat:
                st.error(f"Uploaded file is missing required feature columns: {missing_feat}")
            else:
                X_new = new_data[feature_names].dropna()
                X_new_scaled = scaler.transform(X_new) if use_scaling else X_new.values

                results_df = new_data.loc[X_new.index].copy()
                for name, info in models.items():
                    model_obj = info["model"]
                    inp = X_new_scaled if info["scaled"] else X_new
                    preds = model_obj.predict(inp)
                    results_df[f"{name} Prediction"] = [label_names.get(p, str(p)) for p in preds]

                st.success(f"Generated predictions for {len(results_df)} samples!")
                st.dataframe(results_df, use_container_width=True)

                out_csv = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Predictions CSV",
                    data=out_csv,
                    file_name="iris_predictions_output.csv",
                    mime="text/csv",
                    type="primary"
                )
        except Exception as e:
            st.error(f"Failed to process batch prediction file: {e}")
