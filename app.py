import os
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, hog

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================
BASE_DIR = Path(__file__).resolve().parent

CNN_PATH = BASE_DIR / "best_pneumonia_model.keras"
SVM_PATH = BASE_DIR / "svm_pneumonia.joblib"
RF_PATH = BASE_DIR / "rf_pneumonia.joblib"

CLASS_NAMES = {0: "NORMAL", 1: "PNEUMONIA"}
EXPECTED_ML_FEATURES = 1853

st.set_page_config(
    page_title="Deteksi Pneumonia - 3 Model",
    page_icon="🫁",
    layout="wide",
)

# ============================================================
# PEMUATAN MODEL
# ============================================================
@st.cache_resource
def load_models():
    missing = [
        str(path.name)
        for path in (CNN_PATH, SVM_PATH, RF_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "File model berikut belum ditemukan di folder aplikasi: "
            + ", ".join(missing)
        )

    # compile=False karena aplikasi hanya melakukan inferensi/prediksi.
    cnn_model = tf.keras.models.load_model(CNN_PATH, compile=False)
    svm_model = joblib.load(SVM_PATH)
    rf_model = joblib.load(RF_PATH)

    # Memastikan model ML menerima jumlah fitur yang benar.
    svm_features = getattr(svm_model, "n_features_in_", None)
    rf_features = getattr(rf_model, "n_features_in_", None)

    if svm_features != EXPECTED_ML_FEATURES:
        raise ValueError(
            f"Jumlah fitur SVM tidak sesuai. Diharapkan "
            f"{EXPECTED_ML_FEATURES}, ditemukan {svm_features}."
        )
    if rf_features != EXPECTED_ML_FEATURES:
        raise ValueError(
            f"Jumlah fitur Random Forest tidak sesuai. Diharapkan "
            f"{EXPECTED_ML_FEATURES}, ditemukan {rf_features}."
        )

    return cnn_model, svm_model, rf_model


# ============================================================
# PREPROCESSING CNN: GRAYSCALE -> RESIZE 224 -> CLAHE -> RGB
# Model CNN sudah memiliki mobilenet_v2.preprocess_input
# di dalam arsitekturnya, sehingga jangan dinormalisasi lagi.
# ============================================================
def preprocess_for_cnn(rgb_image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (224, 224))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    rgb_processed = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    return rgb_processed


# ============================================================
# EKSTRAKSI FITUR SVM & RANDOM FOREST
# Mengikuti fungsi extract_pcvk_features pada notebook:
# citra grayscale asli -> resize 128x128 (tanpa CLAHE)
# HOG + GLCM + statistik + histogram intensitas.
# ============================================================
def extract_pcvk_features(rgb_image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    img_small = cv2.resize(gray, (128, 128))

    # 1. HOG
    hog_feat = hog(
        img_small,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    # 2. GLCM: 32 level, 2 jarak, 4 sudut
    img_quant = (img_small // 8).astype(np.uint8)
    glcm = graycomatrix(
        img_quant,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )

    glcm_props = []
    for prop in [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM",
    ]:
        glcm_props.extend(graycoprops(glcm, prop).ravel())
    glcm_feat = np.asarray(glcm_props, dtype=np.float32)

    # 3. Statistik intensitas
    pixels = img_small.ravel().astype(np.float32)
    stat_feat = np.asarray(
        [
            np.mean(pixels),
            np.std(pixels),
            float(skew(pixels)),
            float(kurtosis(pixels)),
            np.percentile(pixels, 10),
            np.percentile(pixels, 25),
            np.percentile(pixels, 50),
            np.percentile(pixels, 75),
            np.percentile(pixels, 90),
        ],
        dtype=np.float32,
    )

    # 4. Histogram 32 bin, dinormalisasi
    hist_feat = cv2.calcHist(
        [img_small], [0], None, [32], [0, 256]
    ).ravel()
    hist_feat = hist_feat / (np.sum(hist_feat) + 1e-8)

    features = np.concatenate(
        [hog_feat, glcm_feat, stat_feat, hist_feat]
    ).astype(np.float32)

    if features.shape[0] != EXPECTED_ML_FEATURES:
        raise ValueError(
            f"Ekstraksi menghasilkan {features.shape[0]} fitur, "
            f"seharusnya {EXPECTED_ML_FEATURES}."
        )

    return features.reshape(1, -1)


# ============================================================
# FUNGSI PREDIKSI
# ============================================================
def predict_probability(model, features: np.ndarray) -> float:
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    positive_index = classes.index(1)
    return float(probabilities[positive_index])


# ============================================================
# TAMPILAN
# ============================================================
st.title("🫁 Klasifikasi Pneumonia dari Citra X-Ray")
st.caption(
    "Perbandingan tiga model machine learning: "
    "MobileNetV2 (CNN), Support Vector Machine (SVM), dan Random Forest."
)

st.info(
    "Aplikasi ini merupakan prototipe akademik untuk klasifikasi citra X-ray, "
    "bukan alat diagnosis medis. Hasil harus ditinjau oleh tenaga medis."
)

with st.sidebar:
    st.header("Pengaturan Prediksi")
    threshold = st.slider(
        "Threshold klasifikasi",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
        help=(
            "Nilai awal 0,40 mengikuti mode screening pada notebook. "
            "Probabilitas >= threshold diklasifikasikan sebagai PNEUMONIA."
        ),
    )
    st.markdown("---")
    st.write("**Model yang digunakan**")
    st.write("1. MobileNetV2 (CNN)")
    st.write("2. SVM (HOG + GLCM + intensitas)")
    st.write("3. Random Forest (HOG + GLCM + intensitas)")

uploaded_file = st.file_uploader(
    "Unggah gambar X-Ray dada",
    type=["jpg", "jpeg", "png"],
    help="Format yang didukung: JPG, JPEG, dan PNG.",
)

if uploaded_file is not None:
    try:
        pil_image = Image.open(uploaded_file).convert("RGB")
        rgb_image = np.asarray(pil_image)

        left, right = st.columns([1, 1])
        with left:
            st.subheader("Gambar yang diunggah")
            st.image(rgb_image, use_container_width=True)

        with st.spinner("Memuat model dan melakukan prediksi dengan 3 model..."):
            cnn_model, svm_model, rf_model = load_models()

            # MobileNetV2: preprocessing CLAHE 224x224.
            cnn_input = preprocess_for_cnn(rgb_image)
            cnn_batch = np.expand_dims(
                cnn_input.astype(np.float32), axis=0
            )
            cnn_probability = float(
                np.asarray(
                    cnn_model.predict(cnn_batch, verbose=0)
                ).reshape(-1)[0]
            )

            # SVM dan Random Forest: fitur dari grayscale asli 128x128.
            ml_features = extract_pcvk_features(rgb_image)
            svm_probability = predict_probability(
                svm_model, ml_features
            )
            rf_probability = predict_probability(
                rf_model, ml_features
            )

        predictions = [
            ("MobileNetV2 (CNN)", cnn_probability),
            ("SVM", svm_probability),
            ("Random Forest", rf_probability),
        ]

        with right:
            st.subheader("Citra hasil preprocessing CNN")
            st.image(cnn_input, use_container_width=True, clamp=True)

        st.markdown("---")
        st.subheader("Hasil Perbandingan Ketiga Model")

        result_columns = st.columns(3)
        for column, (model_name, probability) in zip(
            result_columns, predictions
        ):
            predicted_class = (
                "PNEUMONIA" if probability >= threshold else "NORMAL"
            )
            with column:
                st.metric(
                    label=model_name,
                    value=predicted_class,
                    delta=f"Probabilitas pneumonia: {probability:.2%}",
                    delta_color="off",
                )
                st.progress(
                    min(max(probability, 0.0), 1.0),
                    text=f"P(PNEUMONIA): {probability:.2%}",
                )

        st.markdown("### Ringkasan Prediksi")
        table_rows = []
        for model_name, probability in predictions:
            table_rows.append(
                {
                    "Model": model_name,
                    "Probabilitas PNEUMONIA": f"{probability:.2%}",
                    "Prediksi": (
                        "PNEUMONIA"
                        if probability >= threshold
                        else "NORMAL"
                    ),
                    "Threshold": f"{threshold:.2f}",
                }
            )
        st.dataframe(
            table_rows,
            use_container_width=True,
            hide_index=True,
        )

        pneumonia_votes = sum(
            probability >= threshold
            for _, probability in predictions
        )
        st.write(
            f"**Kesepakatan model:** {pneumonia_votes} dari 3 model "
            "mengklasifikasikan gambar sebagai PNEUMONIA."
        )
        st.caption(
            "Kesepakatan model bukan diagnosis atau probabilitas gabungan. "
            "Setiap model menghasilkan prediksi secara independen."
        )

    except FileNotFoundError as error:
        st.error(f"File model belum lengkap: {error}")
        st.write(
            "Pastikan ketiga file model berada satu folder dengan app.py."
        )
    except Exception as error:
        st.error("Prediksi gagal dijalankan.")
        st.exception(error)

else:
    st.warning("Silakan unggah gambar X-Ray untuk memulai prediksi.")

st.markdown("---")
st.caption(
    "Proyek Akhir PCVK — Klasifikasi Citra X-Ray Dada | "
    "NORMAL vs PNEUMONIA"
)
