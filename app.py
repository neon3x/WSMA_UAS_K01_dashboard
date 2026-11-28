"""
WSMA UAS - Dashboard Segmentasi Pelanggan (RFM + K-Means)
Dataset: Online Retail II UCI (Des 2009 - Des 2011)

Jalankan lokal :  streamlit run app.py
Deploy         :  Streamlit Community Cloud (lihat README.md)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------- konfigurasi
st.set_page_config(page_title="Segmentasi Pelanggan Online Retail II",
                   page_icon="📊", layout="wide")

DATA = Path(__file__).parent / "data"
URUT_SEG = ["Champions", "Loyal Mulai Pasif", "Pelanggan Baru / Potensial", "Hibernating"]
WARNA_SEG = {"Champions": "#0B2747", "Loyal Mulai Pasif": "#0FA3A3",
             "Pelanggan Baru / Potensial": "#E07A5F", "Hibernating": "#81B29A"}
ABU = "#BFC8D0"


@st.cache_data
def muat():
    pel = pd.read_csv(DATA / "dash_pelanggan.csv")
    bul = pd.read_csv(DATA / "dash_bulanan.csv")
    per = pd.read_csv(DATA / "dash_persona.csv")
    return pel, bul, per


pel, bul, persona = muat()
seg_ada = [s for s in URUT_SEG if s in pel["Segmen_KMeans"].unique()] + \
          sorted(set(pel["Segmen_KMeans"]) - set(URUT_SEG))
bulan_semua = sorted(bul["YearMonth"].unique())

# ---------------------------------------------------------------- filter
st.sidebar.header("Filter")
pilih_seg = st.sidebar.multiselect("Segmen (K-Means)", seg_ada, default=seg_ada)
wilayah = st.sidebar.radio("Wilayah", ["Semua", "United Kingdom", "Di luar UK"])
awal, akhir = st.sidebar.select_slider("Periode (untuk tren)", options=bulan_semua,
                                       value=(bulan_semua[0], bulan_semua[-1]))
st.sidebar.caption("Recency, Frequency, dan Monetary dihitung untuk seluruh periode "
                   "(Des 2009 – 9 Des 2011). Filter periode hanya mengubah KPI transaksi dan grafik tren.")
st.sidebar.markdown("---")
st.sidebar.caption("ID pelanggan dipseudonimkan (SHA-256 + salt). Semua angka disajikan agregat.")


def saring_wilayah(d):
    if wilayah == "United Kingdom":
        return d[d["Country"] == "United Kingdom"]
    if wilayah == "Di luar UK":
        return d[d["Country"] != "United Kingdom"]
    return d


p = saring_wilayah(pel[pel["Segmen_KMeans"].isin(pilih_seg)])
b = saring_wilayah(bul[bul["Segmen_KMeans"].isin(pilih_seg)])
b = b[(b["YearMonth"] >= awal) & (b["YearMonth"] <= akhir)]

# ---------------------------------------------------------------- judul
st.title("Segmentasi Pelanggan E-Commerce: RFM + K-Means")
st.markdown("**Pertanyaan:** segmen pelanggan mana yang paling bernilai, mana yang mulai hilang, "
            "dan tindakan pemasaran apa yang sesuai untuk tiap segmen?")

if p.empty:
    st.warning("Tidak ada data untuk kombinasi filter ini.")
    st.stop()

# ---------------------------------------------------------------- KPI (6 metrik)
pend_total = b["pendapatan"].sum()
trx_total = b["transaksi"].sum()
aov = pend_total / trx_total if trx_total else 0
mon_all = p["Monetary"].sum()
pangsa_champ = p.loc[p["Segmen_KMeans"] == "Champions", "Monetary"].sum() / mon_all * 100 if mon_all else 0
pct_hib = (p["Segmen_KMeans"] == "Hibernating").mean() * 100
pct_ulang = (p["Frequency"] > 1).mean() * 100

k = st.columns(6)
k[0].metric("Pendapatan (periode)", f"£{pend_total/1e6:,.2f} jt")
k[1].metric("Pelanggan", f"{len(p):,}")
k[2].metric("Rata-rata nilai transaksi", f"£{aov:,.0f}")
k[3].metric("Pangsa pendapatan Champions", f"{pangsa_champ:.1f}%")
k[4].metric("Pelanggan Hibernating", f"{pct_hib:.1f}%")
k[5].metric("Pelanggan belanja berulang", f"{pct_ulang:.1f}%")

# ---------------------------------------------------------------- baris 1
c1, c2 = st.columns([3, 2])
with c1:
    tren = b.groupby(["YearMonth", "Segmen_KMeans"], as_index=False)["pendapatan"].sum()
    fig = px.bar(tren, x="YearMonth", y="pendapatan", color="Segmen_KMeans",
                 category_orders={"Segmen_KMeans": seg_ada}, color_discrete_map=WARNA_SEG,
                 labels={"YearMonth": "", "pendapatan": "Pendapatan (GBP)", "Segmen_KMeans": "Segmen"},
                 title="Pendapatan bulanan per segmen")
    fig.update_layout(legend=dict(orientation="h", y=-0.25), margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Desember 2011 hanya berisi data sampai tanggal 9.")
with c2:
    porsi = p.groupby("Segmen_KMeans").agg(pelanggan=("customer_id", "size"),
                                           pendapatan=("Monetary", "sum")).reindex(
        [s for s in seg_ada if s in p["Segmen_KMeans"].unique()])
    porsi = (porsi / porsi.sum() * 100).reset_index().melt(
        id_vars="Segmen_KMeans", var_name="ukuran", value_name="persen")
    porsi["ukuran"] = porsi["ukuran"].map({"pelanggan": "% pelanggan", "pendapatan": "% pendapatan"})
    fig = px.bar(porsi, y="Segmen_KMeans", x="persen", color="ukuran", barmode="group", orientation="h",
                 color_discrete_map={"% pelanggan": ABU, "% pendapatan": "#0B2747"},
                 labels={"Segmen_KMeans": "", "persen": "%", "ukuran": ""},
                 title="Porsi pelanggan vs porsi pendapatan")
    fig.update_layout(yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.2),
                      margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- baris 2
c3, c4 = st.columns([3, 2])
with c3:
    sampel = p.sample(min(len(p), 3000), random_state=1)
    fig = px.scatter(sampel, x="Frequency", y="Monetary", color="Segmen_KMeans", log_x=True, log_y=True,
                     category_orders={"Segmen_KMeans": seg_ada}, color_discrete_map=WARNA_SEG,
                     opacity=.55, hover_data={"Recency": True, "Segmen_RFM": True},
                     labels={"Segmen_KMeans": "Segmen", "Frequency": "Frequency (log)",
                             "Monetary": "Monetary GBP (log)"},
                     title="Frequency vs Monetary per pelanggan")
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(legend=dict(orientation="h", y=-0.25), margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)
with c4:
    prof = (p.groupby("Segmen_KMeans")
              .agg(Pelanggan=("customer_id", "size"), Recency=("Recency", "median"),
                   Frequency=("Frequency", "median"), Monetary=("Monetary", "median"))
              .reindex([s for s in seg_ada if s in p["Segmen_KMeans"].unique()]))
    st.markdown("**Profil median per segmen**")
    st.dataframe(prof.style.format({"Pelanggan": "{:,.0f}", "Recency": "{:,.0f} hari",
                                    "Frequency": "{:,.0f}x", "Monetary": "£{:,.0f}"}),
                 use_container_width=True)
    silang = pd.crosstab(p["Segmen_RFM"], p["Segmen_KMeans"])
    silang = silang[[s for s in seg_ada if s in silang.columns]]
    fig = px.imshow(silang, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                    labels=dict(x="", y="", color="pelanggan"),
                    title="Segmen RFM Scoring vs K-Means")
    fig.update_layout(coloraxis_showscale=False, margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- rekomendasi
st.subheader("Rekomendasi tindakan per segmen")
tampil = persona[persona["Segmen"].isin(pilih_seg)].copy()
tampil["Segmen"] = pd.Categorical(tampil["Segmen"], categories=seg_ada, ordered=True)
st.dataframe(tampil.sort_values("Segmen")[["Segmen", "Bukti", "Tindakan", "Pemilik", "Waktu", "KPI", "Prioritas"]],
             hide_index=True, use_container_width=True)
st.caption("Sumber: Online Retail II, UCI Machine Learning Repository. Bukti dihitung dari seluruh pelanggan "
           "(tidak terpengaruh filter). Rekomendasi belum diuji; ukur dampaknya dengan uji A/B.")
