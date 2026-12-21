# Pneumonia X-Ray Classification — 3 Models

## Struktur
- `app.py`: aplikasi Streamlit
- `requirements.txt`: dependensi Python
- `best_pneumonia_model.keras`: model MobileNetV2 (CNN)
- `svm_pneumonia.joblib`: pipeline StandardScaler + SVM
- `rf_pneumonia.joblib`: model Random Forest

## Menjalankan secara lokal
1. Gunakan Python 3.11.
2. Buat virtual environment.
3. Instal dependensi: `pip install -r requirements.txt`
4. Jalankan: `streamlit run app.py`

Aplikasi menerima gambar X-ray JPG/JPEG/PNG dan menampilkan prediksi dari ketiga model.

Catatan: prototipe akademik, bukan alat diagnosis medis.
