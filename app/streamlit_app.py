"""Antarmuka petugas bank sampah (Streamlit) — memanggil REST API FastAPI.

    uvicorn app.api:app --port 8000          # terminal 1
    streamlit run app/streamlit_app.py       # terminal 2
"""
import base64
import os
import time

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("SBS_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Smart Bank Sampah", page_icon="♻️", layout="wide")
st.title("♻️ Smart Bank Sampah")
st.caption("Identifikasi jenis sampah daur ulang dari foto untuk mempercepat penerimaan setoran nasabah.")


@st.cache_data(ttl=60)
def get_kelas():
    return requests.get(f"{API}/kelas", timeout=10).json()


try:
    health = requests.get(f"{API}/health", timeout=5).json()
    kelas = get_kelas()
except requests.RequestException:
    st.error(f"API tidak dapat dihubungi di {API}. Jalankan dulu: `uvicorn app.api:app --port 8000`")
    st.stop()

kelas_map = {k["kelas"]: k for k in kelas}
with st.sidebar:
    st.subheader("Status sistem")
    st.write(f"Model: `{health['model']}` di `{health['device']}`")
    if health.get("test_f1"):
        st.write(f"Macro-F1 data uji: **{health['test_f1']:.3f}**")
    st.subheader("Daftar harga acuan (Rp/kg)")
    st.dataframe(pd.DataFrame(kelas)[["nama", "harga_per_kg", "kategori"]], hide_index=True)
    st.caption("Harga ilustratif — sesuaikan dengan harga pengepul setempat (app/harga_sampah.json).")

tab1, tab2 = st.tabs(["📷 Terima setoran", "📒 Riwayat setoran"])

with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        sumber = st.radio("Sumber gambar", ["Unggah foto", "Kamera"], horizontal=True)
        img = st.file_uploader("Foto satu item sampah", type=["jpg", "jpeg", "png", "webp"]) \
            if sumber == "Unggah foto" else st.camera_input("Ambil foto")
        if img:
            st.image(img, caption="Gambar masukan", use_container_width=True)

    if img:
        data = img.getvalue()
        t0 = time.perf_counter()
        r = requests.post(f"{API}/predict", files={"file": ("img", data)}, timeout=30)
        rt = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            st.error(r.json().get("detail", "Gagal memproses gambar"))
            st.stop()
        res = r.json()
        with c2:
            st.subheader(f"Prediksi: {res['nama']}")
            st.metric("Keyakinan", f"{res['confidence']:.1%}")
            st.caption(f"Waktu respons end-to-end: {rt:.0f} ms (inferensi model {res['waktu_inferensi_ms']} ms)")
            if res["prediksi"] == "battery":
                st.error("⚠️ Limbah B3 terdeteksi. " + res["penanganan"])
            elif res["perlu_cek_manual"]:
                st.warning("Keyakinan rendah — mohon petugas memeriksa dan mengoreksi jenis sampah.")
            else:
                st.success(res["penanganan"])
            st.bar_chart(pd.DataFrame(res["top_k"]).set_index("nama")["prob"])
            if st.checkbox("Tampilkan Grad-CAM (area yang diperhatikan model)"):
                ex = requests.post(f"{API}/explain", files={"file": ("img", data)}, timeout=60).json()
                st.image(base64.b64decode(ex["gradcam_png_base64"]), width=280)

        st.divider()
        st.subheader("Catat setoran")
        with st.form("setoran"):
            f1, f2, f3 = st.columns(3)
            nasabah = f1.text_input("Nama / ID nasabah")
            pilihan = list(kelas_map)
            kelas_final = f2.selectbox("Jenis sampah (koreksi bila perlu)", pilihan,
                                       index=pilihan.index(res["prediksi"]),
                                       format_func=lambda k: kelas_map[k]["nama"])
            berat = f3.number_input("Berat (kg)", min_value=0.01, max_value=1000.0, value=1.0, step=0.1)
            harga = kelas_map[kelas_final]["harga_per_kg"]
            st.write(f"Estimasi nilai: **Rp {harga * berat:,.0f}** ({berat} kg × Rp {harga:,}/kg)")
            if st.form_submit_button("Simpan setoran", type="primary"):
                if not nasabah.strip():
                    st.error("Nama/ID nasabah wajib diisi.")
                else:
                    s = requests.post(f"{API}/setoran", json={
                        "nasabah": nasabah.strip(), "kelas": kelas_final, "prediksi_model": res["prediksi"],
                        "confidence": res["confidence"], "berat_kg": berat}, timeout=10)
                    if s.ok:
                        st.success(f"Tersimpan (ID {s.json()['id']}), nilai Rp {s.json()['nilai_rp']:,.0f}")
                    else:
                        st.error(s.text)

with tab2:
    rows = requests.get(f"{API}/setoran", params={"limit": 200}, timeout=10).json()
    if not rows:
        st.info("Belum ada setoran tercatat.")
    else:
        df = pd.DataFrame(rows)
        df["jenis"] = df["kelas"].map(lambda k: kelas_map[k]["nama"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah transaksi", len(df))
        m2.metric("Total berat", f"{df.berat_kg.sum():.1f} kg")
        m3.metric("Total nilai", f"Rp {df.nilai_rp.sum():,.0f}")
        st.caption(f"Prediksi model dikoreksi petugas pada {df.dikoreksi.mean():.0%} transaksi.")
        st.dataframe(df[["id", "waktu", "nasabah", "jenis", "berat_kg", "harga_per_kg", "nilai_rp",
                         "confidence", "dikoreksi"]], hide_index=True, use_container_width=True)
