import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import skew

PATH_MODEL = 'model_alpukat_rf.pkl'


@st.cache_resource
def muat_model(path: str) -> dict:
    return joblib.load(path)


def ekstrak_fitur_hsv(img_bgr: np.ndarray, ukuran: tuple) -> list:
    img = cv2.resize(img_bgr, ukuran)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    fitur = []
    for kanal in range(3):
        data = hsv[:, :, kanal].astype(np.float64).ravel()
        fitur.append(np.mean(data))
        fitur.append(np.std(data))
        fitur.append(skew(data))
    return fitur


st.set_page_config(page_title='Klasifikasi Kematangan Alpukat Mentega', page_icon='🥑')
st.title('Klasifikasi Kematangan Alpukat Mentega')
st.write('Upload foto alpukat untuk memprediksi kematangannya.')

paket = muat_model(PATH_MODEL)
model = paket['model']
nama_fitur = paket['nama_fitur']
ukuran_gambar = paket['ukuran_gambar']

file_upload = st.file_uploader('Pilih foto', type=['jpg', 'jpeg', 'png'])

if file_upload is not None:
    byte_gambar = np.frombuffer(file_upload.read(), dtype=np.uint8)
    img_bgr = cv2.imdecode(byte_gambar, cv2.IMREAD_COLOR)

    if img_bgr is None:
        st.error('Foto gagal dibaca. Coba file lain.')
    else:
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                 caption='Foto yang diupload', use_container_width=True)

        fitur = ekstrak_fitur_hsv(img_bgr, ukuran_gambar)
        fitur_df = pd.DataFrame([fitur], columns=nama_fitur)

        prediksi = model.predict(fitur_df)[0]
        proba = model.predict_proba(fitur_df)[0] * 100

        st.subheader(f'Prediksi: {prediksi}')

        kolom = st.columns(len(model.classes_))
        for k, nama_kelas, p in zip(kolom, model.classes_, proba):
            k.metric(str(nama_kelas), f'{p:.2f}%')