import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Iris Flora Lab — ML Species Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_COLS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
RANDOM_STATE = 42

SPECIES_META = {
    "Iris-setosa": {
        "color": "#8b5cf6",
        "badge": "Setosa",
        "note": "Compact petals; cleanly separable from other species.",
    },
    "Iris-versicolor": {
        "color": "#14b8a6",
        "badge": "Versicolor",
        "note": "Mid-range dimensions; occasional boundary overlap with Virginica.",
    },
    "Iris-virginica": {
        "color": "#f59e0b",
        "badge": "Virginica",
        "note": "Longest petals & sepals; strongest late-stage dimensions.",
    },
}

PRESETS = {
    "Custom": None,
    "Setosa Sample": (5.0, 3.5, 1.4, 0.2),
    "Versicolor Sample": (5.9, 2.8, 4.3, 1.3),
    "Virginica Sample": (6.7, 3.1, 5.6, 2.1),
}

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 10%, rgba(139, 92, 246, 0.14), transparent 36%),
                radial-gradient(circle at 88% 18%, rgba(20, 184, 166, 0.12), transparent 38%),
                #0b0f14;
        }
        .hero-banner {
            padding: 1.35rem 1.6rem;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.09);
            background: linear-gradient(135deg, rgba(20, 184, 166, 0.12), rgba(139, 92, 246, 0.12));
            margin-bottom: 1.15rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            color: #f8fafc;
        }
        .hero-sub {
            color: #cbd5e1;
            margin: 0.35rem 0 0 0;
            font-size: 0.96rem;
        }
        .species-card {
            padding: 0.95rem 1.1rem;
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            background: rgba(17, 24, 39, 0.72);
            margin-bottom: 0.7rem;
        }
        .species-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.85rem;
            color: #94a3b8;
        }
        .species-name {
            font-size: 1.2rem;
            font-weight: 700;
            margin: 0.2rem 0;
        }
        .species-conf {
            font-size: 0.88rem;
            color: #e2e8f0;
        }
        .consensus-pill {
            display: inline-block;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 0.85rem;
            border: 1px solid rgba(255, 255, 255, 0.14);
            background: rgba(30, 41, 59, 0.85);
            color: #f8fafc;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv("Iris.csv")


@st.cache_resource
def train_models(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df["Species"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.50, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "KNN (k=5, Scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Logistic Regression (Scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Gaussian Naive Bayes": GaussianNB(),
    }

    rows = []
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds_all = pipe.predict(X)
        rows.append({
            "Model": name,
            "Full_150_Acc": round(float(accuracy_score(y, preds_all)), 4),
            "Macro_F1": round(float(f1_score(y, preds_all, average="macro")), 4),
        })

    metrics_df = pd.DataFrame(rows).sort_values("Macro_F1", ascending=False).reset_index(drop=True)
    return models, metrics_df


df = load_data()
models, metrics_df = train_models(df)

st.markdown(
    """
    <div class="hero-banner">
        <p class="hero-title">🌸 Iris Flora Lab — ML Species Classifier</p>
        <p class="hero-sub">
            Interactive botanical benchmark comparing <strong>KNN</strong>, <strong>Logistic Regression</strong>,
            and <strong>Gaussian Naive Bayes</strong> under the 50% train / 100% evaluation protocol.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Specimen Presets")
    preset_choice = st.selectbox("Load sample measurements", list(PRESETS.keys()))
    st.divider()
    st.caption("Dataset: 150 balanced samples (50 per species), 0 missing values, `Id` excluded.")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

preset_vals = PRESETS[preset_choice]
defaults = preset_vals if preset_vals is not None else (5.8, 3.0, 4.3, 1.3)

tab_predict, tab_scatter = st.tabs(["🔬 Live Classifier", "📊 Petal Scatter Context"])

with tab_predict:
    col_in, col_out = st.columns([1.05, 1.15], gap="large")

    with col_in:
        st.subheader("Morphological Inputs (cm)")
        sepal_l = st.slider("Sepal Length (cm)", 4.0, 8.5, float(defaults[0]), 0.1)
        sepal_w = st.slider("Sepal Width (cm)", 1.8, 4.8, float(defaults[1]), 0.1)
        petal_l = st.slider("Petal Length (cm)", 0.8, 7.2, float(defaults[2]), 0.1)
        petal_w = st.slider("Petal Width (cm)", 0.1, 2.8, float(defaults[3]), 0.1)

        sample = pd.DataFrame([{
            "SepalLengthCm": sepal_l,
            "SepalWidthCm": sepal_w,
            "PetalLengthCm": petal_l,
            "PetalWidthCm": petal_w,
        }])[FEATURE_COLS]

    with col_out:
        st.subheader("Model Predictions")
        preds_list = []
        prob_rows = []

        for name, pipe in models.items():
            pred = pipe.predict(sample)[0]
            probs = pipe.predict_proba(sample)[0]
            classes = list(pipe.classes_)
            prob_map = {c: float(p) for c, p in zip(classes, probs)}
            conf = max(prob_map.values())
            meta = SPECIES_META[pred]
            preds_list.append(pred)
            prob_rows.append({"Model": name, **prob_map})

            st.markdown(
                f"""
                <div class="species-card" style="border-left: 5px solid {meta['color']};">
                    <div class="species-head">
                        <span>{name}</span>
                        <span>{meta['badge']}</span>
                    </div>
                    <div class="species-name" style="color: {meta['color']};">{pred}</div>
                    <div class="species-conf">Confidence: <strong>{conf:.1%}</strong> · {meta['note']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        agree_count = preds_list.count(max(set(preds_list), key=preds_list.count))
        top_species = max(set(preds_list), key=preds_list.count)
        st.markdown(
            f'<div class="consensus-pill">Model Consensus: {agree_count}/3 agree on {top_species}</div>',
            unsafe_allow_html=True,
        )

        prob_df = pd.DataFrame(prob_rows).set_index("Model")
        st.bar_chart(prob_df, height=210)

with tab_scatter:
    st.subheader("Where Your Specimen Sits in `Iris.csv`")
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    fig.patch.set_facecolor("#0b0f14")
    ax.set_facecolor("#111827")

    for species, meta in SPECIES_META.items():
        sub = df[df["Species"] == species]
        ax.scatter(
            sub["PetalLengthCm"],
            sub["PetalWidthCm"],
            label=species,
            color=meta["color"],
            alpha=0.78,
            edgecolors="#f8fafc",
            linewidths=0.4,
            s=52,
        )

    ax.scatter(
        [petal_l],
        [petal_w],
        marker="*",
        s=320,
        color="#ffffff",
        edgecolors="#ef4444",
        linewidths=1.4,
        zorder=5,
        label="Current Specimen",
    )
    ax.set_xlabel("PetalLengthCm", color="#e2e8f0")
    ax.set_ylabel("PetalWidthCm", color="#e2e8f0")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    plt.tight_layout()
    st.pyplot(fig)