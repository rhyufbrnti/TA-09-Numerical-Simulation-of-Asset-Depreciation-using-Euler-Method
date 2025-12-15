import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error


# =========================
# Helpers
# =========================
def euler_decay(y0: float, k: float, h: float, n_steps: int):
    """
    Simulasi peluruhan: dy/dt = -k*y dengan Metode Euler.
    Menghasilkan t dan y_sim sepanjang n_steps.
    """
    t = np.arange(0, n_steps + 1, 1)
    y = np.zeros(n_steps + 1, dtype=float)
    y[0] = float(y0)

    for i in range(n_steps):
        y[i + 1] = y[i] + h * (-k * y[i])

    return t, y


@st.cache_data
def load_timeseries(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Validasi minimal
    required = {"t_idx", "price_median"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV wajib punya kolom {required}. Kolom hilang: {missing}")

    # Pastikan rapi
    df = df.sort_values("t_idx").reset_index(drop=True)
    df["t_idx"] = pd.to_numeric(df["t_idx"], errors="coerce").astype(int)
    df["price_median"] = pd.to_numeric(df["price_median"], errors="coerce")

    # Drop NaN penting
    df = df.dropna(subset=["t_idx", "price_median"]).reset_index(drop=True)
    return df


def load_defaults(json_path: str):
    p = Path(json_path)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# =========================
# Page config (UI)
# =========================
st.set_page_config(
    page_title="Simulator Penyusutan Nilai Aset (Euler)",
    page_icon="📉",
    layout="wide",
)

st.title("📉 Simulator Penyusutan Nilai Aset Mobil (Metode Euler)")
st.caption(
    "Studi kasus: penyusutan nilai aset (used car) menggunakan PDB peluruhan "
    r"$\frac{dy}{dt}=-k\,y$ dan simulasi numerik Metode Euler."
)

# =========================
# Load data + defaults
# =========================
DATA_FILE = "timeseries_used_car.csv"
PARAM_FILE = "model_params.json"

try:
    ts = load_timeseries(DATA_FILE)
except Exception as e:
    st.error(
        f"Gagal memuat `{DATA_FILE}`.\n\n"
        "Pastikan file CSV berada di folder yang sama dengan `app.py`.\n\n"
        f"Detail: {e}"
    )
    st.stop()

defaults = load_defaults(PARAM_FILE) or {}
y0_default = float(defaults.get("y0", ts["price_median"].iloc[0]))
k_default = float(defaults.get("k_default", 0.12))
h_default = float(defaults.get("h_default", 1.0))

# Durasi = jumlah titik - 1 (agar panjang sama)
T = int(len(ts) - 1)

# =========================
# Sidebar controls
# =========================
with st.sidebar:
    st.header("⚙️ Kontrol Simulasi")

    st.markdown("Atur parameter model untuk melihat perubahan kurva simulasi.")

    k = st.slider(
        "Laju penyusutan (k)",
        min_value=0.01,
        max_value=0.50,
        value=float(np.clip(k_default, 0.01, 0.50)),
        step=0.005,
        help="Semakin besar k, penurunan harga makin cepat.",
    )

    h = st.slider(
        "Step size (h)",
        min_value=0.1,
        max_value=2.0,
        value=float(np.clip(h_default, 0.1, 2.0)),
        step=0.1,
        help="Semakin kecil h, simulasi lebih halus (namun lebih banyak langkah jika durasi ditambah).",
    )

    y0 = st.number_input(
        "Kondisi awal (y0) – harga awal (lakhs)",
        min_value=0.1,
        value=float(max(0.1, y0_default)),
        step=0.1,
        help="Harga awal saat t=0. Default diambil dari data (harga median paling baru).",
    )

    st.divider()

    show_points = st.toggle("Tampilkan marker titik", value=True)
    show_year = "year" in ts.columns and st.toggle("Tampilkan label tahun di tabel", value=True)

    st.divider()
    st.markdown("**Tips:** cari k yang membuat MSE paling kecil dan kurva oranye paling mendekati data biru.")

# =========================
# Compute simulation + MSE
# =========================
t_sim, y_sim = euler_decay(y0=y0, k=k, h=h, n_steps=T)

t_data = ts["t_idx"].to_numpy()
y_data = ts["price_median"].to_numpy()

mse = mean_squared_error(y_data, y_sim)
rmse = float(np.sqrt(mse))

# =========================
# Layout
# =========================
colA, colB, colC, colD = st.columns([1.2, 1, 1, 1])

colA.metric("Jumlah titik data", f"{len(ts)}")
colB.metric("k (dipakai)", f"{k:.3f}")
colC.metric("h (dipakai)", f"{h:.1f}")
colD.metric("MSE", f"{mse:.3f}")

st.caption(f"RMSE: **{rmse:.3f}** (lakhs) — semakin kecil semakin baik.")

tab1, tab2, tab3 = st.tabs(["📈 Grafik", "🧾 Data", "ℹ️ Penjelasan"])

with tab1:
    st.subheader("Perbandingan Data Asli vs Simulasi Euler")

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(111)

    # Data asli
    if show_points:
        ax.plot(t_data, y_data, marker="o", linewidth=2, label="Data Asli (Median)")
    else:
        ax.plot(t_data, y_data, linewidth=2, label="Data Asli (Median)")

    # Simulasi
    if show_points:
        ax.plot(t_sim, y_sim, marker="o", linewidth=2, label="Simulasi Euler (Decay)")
    else:
        ax.plot(t_sim, y_sim, linewidth=2, label="Simulasi Euler (Decay)")

    ax.set_title(r"Model: $\frac{dy}{dt}=-k\,y$ (Euler)")
    ax.set_xlabel("Waktu (t)")
    ax.set_ylabel("Harga (lakhs)")
    ax.grid(True)
    ax.legend()

    st.pyplot(fig, clear_figure=True)

    with st.expander("Apa arti grafik ini?"):
        st.write(
            "- Garis **biru**: data riil (median harga per waktu).\n"
            "- Garis **oranye**: hasil simulasi Euler.\n"
            "- Jika kurva oranye mendekati biru dan **MSE kecil**, maka parameter k lebih cocok."
        )

with tab2:
    st.subheader("Tabel Data Asli & Prediksi")

    out = ts.copy()
    out["y_sim"] = y_sim
    out["error"] = out["price_median"] - out["y_sim"]
    out["abs_error"] = out["error"].abs()

    cols = ["t_idx"]
    if show_year:
        cols.append("year")
    cols += ["price_median", "y_sim", "error", "abs_error"]

    st.dataframe(out[cols], use_container_width=True)

    st.download_button(
        label="⬇️ Download hasil (CSV)",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name="hasil_simulasi_euler.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("Ringkasan Model & Cara Pakai")
    st.markdown(
        r"""
**Model matematis:**  
\[
\frac{dy}{dt}=-k\,y
\]
- \(y(t)\): nilai/harga aset  
- \(t\): waktu (diskrit)  
- \(k\): laju penyusutan  

**Metode Euler:**  
\[
y_{n+1}=y_n + h(-k\,y_n)
\]

**Cara pakai aplikasi:**
1. Geser **k** untuk mengubah kecepatan penyusutan.
2. Ubah **h** untuk melihat pengaruh step size.
3. Perhatikan **MSE**: semakin kecil, kurva simulasi semakin mendekati data.

**Catatan penting:**  
Data riil dipengaruhi banyak faktor (merek, kondisi, km, pasar), sehingga model peluruhan sederhana tidak selalu menempel sempurna. Tujuan utama tugas ini adalah simulasi numerik dan visualisasi interaktif.
"""
    )

st.divider()
st.caption("TA-09 — Praktikum Pemodelan dan Simulasi • Streamlit App")
