from pathlib import Path

import joblib
import numpy as np
import streamlit as st


st.set_page_config(page_title="Iris Classifier App", layout="centered")

MODEL_FILES = {
    "KNN": "k-nearest_neighbors_iris.joblib",
    "羅吉斯迴歸": "logistic_regression_iris.joblib",
    "高斯貝葉斯": "gaussian_naive_bayes_iris.joblib",
    "XGBoost": "xgboost_iris.joblib",
}

TARGET_NAMES = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica",
}


@st.cache_resource
def load_scaler_and_models():
    base_dir = Path(__file__).resolve().parent
    scaler = joblib.load(base_dir / "scaler_iris.joblib")
    models = {name: joblib.load(base_dir / file_name) for name, file_name in MODEL_FILES.items()}
    return scaler, models


def inject_styles():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700&display=swap');
            :root {
                --bg: linear-gradient(135deg, #f8f4ed 0%, #dce9f4 100%);
                --card: rgba(255, 255, 255, 0.75);
                --main: #0f3d57;
                --accent: #ff7a59;
            }
            .stApp {
                font-family: 'Outfit', sans-serif;
                background: var(--bg);
            }
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
            }
            .hero {
                background: var(--card);
                border: 1px solid rgba(15, 61, 87, 0.12);
                border-radius: 18px;
                padding: 1.2rem 1.4rem;
                box-shadow: 0 12px 30px rgba(15, 61, 87, 0.08);
                margin-bottom: 1rem;
            }
            .hero h1 {
                color: var(--main);
                margin: 0;
                font-size: 1.9rem;
                letter-spacing: 0.4px;
            }
            .hero p {
                margin-top: 0.5rem;
                color: #365a72;
            }
            .result {
                margin-top: 1rem;
                padding: 0.9rem 1rem;
                border-radius: 12px;
                border-left: 6px solid var(--accent);
                background: rgba(255, 255, 255, 0.82);
                color: #1b3f57;
                font-weight: 500;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    inject_styles()
    st.markdown(
        """
        <div class="hero">
            <h1>Iris 分類模型預測 APP</h1>
            <p>選擇模型、調整 4 個特徵，按下按鈕後即可看到預測花種。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        scaler, models = load_scaler_and_models()
    except Exception as error:
        st.error(f"模型或 scaler 載入失敗：{error}")
        return

    selected_model_name = st.selectbox("選擇分類模型", list(MODEL_FILES.keys()))

    st.subheader("Iris 特徵輸入")
    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.35, 0.1)
    with col2:
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.6, 1.3, 0.1)

    raw_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    if st.button("進行預測", type="primary", use_container_width=True):
        scaled_features = scaler.transform(raw_features)
        model = models[selected_model_name]
        prediction = model.predict(scaled_features)[0]
        pred_label = TARGET_NAMES.get(int(prediction), f"Class {prediction}")

        st.markdown(
            f"<div class='result'>預測結果：<b>{pred_label}</b>（模型：{selected_model_name}）</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"標準化後特徵值：{np.round(scaled_features[0], 3).tolist()}")


if __name__ == "__main__":
    main()
