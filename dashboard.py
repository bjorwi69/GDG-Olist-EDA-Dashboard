"""Dashboard analisis Olist E-Commerce (2016-2018).

Jalankan:  streamlit run dashboard.py
Data dibuat oleh notebook ML_Nama_Kamu.ipynb dan disimpan di folder dashboard_data/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "dashboard_data"
BIRU, MERAH, ABU = "#2F5D8C", "#C8553D", "#9AA5B1"
BUCKET_ORDER = ["Awal >7 hari", "Awal 1–7 hari", "Awal <1 hari", "Telat 0–3 hari", "Telat 3–7 hari", "Telat >7 hari"]

st.set_page_config(page_title="Olist E-Commerce: dari data ke insight", page_icon="📦", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Memuat data...")
def muat():
    df = pd.read_csv(DATA / "main_data.csv", parse_dates=["order_purchase_timestamp"])
    df["purchase_month"] = pd.to_datetime(df["purchase_month"])
    df["terkirim"] = df["delivery_days"].notna()
    df["is_late"] = df["delay_days"] > 0
    df["delay_bucket"] = pd.cut(df["delay_days"], [-np.inf, -7, -1, 0, 3, 7, np.inf], labels=BUCKET_ORDER)
    return (df,
            pd.read_csv(DATA / "rfm_profile.csv"),
            pd.read_csv(DATA / "rfm_sample.csv"),
            pd.read_csv(DATA / "feature_importance.csv"),
            pd.read_csv(DATA / "model_metrics.csv"),
            pd.read_csv(DATA / "category_growth.csv"))


df, rfm_profile, rfm_sample, importance, metrics, growth = muat()


def rp(x):
    return f"R$ {x:,.0f}".replace(",", ".")


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Filter")
bulan = sorted(df["purchase_month"].unique())
bulan_label = {b: pd.Timestamp(b).strftime("%b %Y") for b in bulan}
awal, akhir = st.sidebar.select_slider(
    "Periode pembelian", options=bulan, value=(pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-01")),
    format_func=lambda b: bulan_label[b])
negara = st.sidebar.multiselect("Negara bagian pelanggan", sorted(df["customer_state"].dropna().unique()))
kategori = st.sidebar.multiselect("Kategori produk", sorted(df["category"].dropna().unique()))
st.sidebar.caption("Kosongkan filter untuk menampilkan semua. Data utuh hanya untuk Jan 2017 sampai Agu 2018, "
                   "jadi periode bawaan dibatasi pada rentang itu.")

f = df[(df["purchase_month"] >= awal) & (df["purchase_month"] <= akhir)]
if negara:
    f = f[f["customer_state"].isin(negara)]
if kategori:
    f = f[f["category"].isin(kategori)]

st.title("📦 Olist E-Commerce: dari data ke insight")
st.caption("Brazilian E-Commerce Public Dataset by Olist. Pendapatan dihitung dari harga item (tanpa ongkir), "
           "tidak termasuk order canceled dan unavailable.")

if f.empty:
    st.warning("Tidak ada data untuk kombinasi filter ini.")
    st.stop()

# ------------------------------------------------------------------ KPI
orders = f.drop_duplicates("order_id")
terkirim = orders[orders["terkirim"]]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Pendapatan", rp(f["price"].sum()))
c2.metric("Jumlah order", f"{orders['order_id'].nunique():,}".replace(",", "."))
c3.metric("Pendapatan per order", rp(f["price"].sum() / orders["order_id"].nunique()))
skor = terkirim["review_score"].mean()
c4.metric("Rata-rata skor ulasan", f"{skor:.2f}" if pd.notna(skor) else "-")
c5.metric("Order terlambat", f"{terkirim['is_late'].mean() * 100:.1f}%" if len(terkirim) else "-")

tab_ringkas, tab_jual, tab_kirim, tab_pelanggan, tab_model = st.tabs(
    ["Ringkasan insight", "Penjualan", "Pengiriman dan kepuasan", "Pelanggan (RFM)", "Model"])

# ------------------------------------------------------------------ ringkasan
with tab_ringkas:
    st.subheader("Tiga temuan utama")
    st.markdown("""
**1. Pendapatan terpusat dan pertumbuhannya mendatar.** 8 dari 74 kategori menghasilkan separuh pendapatan.
Pendapatan bulanan naik tajam sepanjang 2017, lalu bergerak di kisaran R\\$ 742 ribu sampai R\\$ 994 ribu per bulan sejak
November 2017. Angka +138% (Jan-Agu 2018 vs 2017) terlihat besar karena basis 2017 kecil.

**2. Keterlambatan menurunkan kepuasan dengan pola ambang.** Ulasan buruk (skor 1-2) berada di 9-11% selama order tiba
lebih awal, 18,9% bila telat 0-3 hari, 59,8% bila telat 3-7 hari, dan 76,3% bila telat lebih dari 7 hari. Tingkat
keterlambatan tertinggi ada di MA, CE, BA, dan RJ. RJ lebih buruk daripada yang bisa dijelaskan jarak.

**3. Retensi sangat rendah dan hanya sedikit dipengaruhi pengalaman kirim.** 3,04% pelanggan berbelanja lebih dari
sekali. Telat pada order pertama dikaitkan dengan peluang kembali 3,23% dibanding 4,09%. Segmen pembeli lama dengan
belanja besar (34,0% pelanggan) menyumbang 61,1% total pembayaran.
""")
    st.info("Ringkasan di atas dihitung dari seluruh data dan tidak berubah mengikuti filter. Angka dan grafik di tab lain "
            "mengikuti filter di sidebar.")

# ------------------------------------------------------------------ penjualan
with tab_jual:
    kiri, kanan = st.columns([1, 1])
    with kiri:
        n_top = st.slider("Jumlah kategori ditampilkan", 5, 20, 10)
        rev = (f.groupby("category").agg(pendapatan=("price", "sum"), order=("order_id", "nunique"))
               .sort_values("pendapatan", ascending=False).head(n_top).iloc[::-1].reset_index())
        fig = px.bar(rev, x="pendapatan", y="category", orientation="h", color_discrete_sequence=[BIRU],
                     hover_data={"order": True, "pendapatan": ":,.0f"}, labels={"pendapatan": "Pendapatan (R$)", "category": ""})
        fig.update_layout(title=f"{n_top} kategori dengan pendapatan tertinggi", height=460, margin=dict(l=0, r=10, t=50, b=0))
        st.plotly_chart(fig, width="stretch")
    with kanan:
        tren = (f.groupby("purchase_month").agg(pendapatan=("price", "sum"), order=("order_id", "nunique")).reset_index())
        fig = px.line(tren, x="purchase_month", y="pendapatan", markers=True, color_discrete_sequence=[BIRU],
                      labels={"purchase_month": "", "pendapatan": "Pendapatan (R$)"}, hover_data={"order": True})
        fig.update_layout(title="Pendapatan bulanan", height=460, margin=dict(l=0, r=10, t=50, b=0))
        st.plotly_chart(fig, width="stretch")

    st.markdown("##### Pertumbuhan 10 kategori teratas: Jan-Agu 2018 dibanding Jan-Agu 2017")
    g = growth.sort_values("growth_%")
    fig = px.bar(g, x="growth_%", y="category", orientation="h",
                 color=g["growth_%"] < 0, color_discrete_map={True: MERAH, False: BIRU},
                 labels={"growth_%": "Pertumbuhan (%)", "category": ""})
    fig.update_layout(showlegend=False, height=380, margin=dict(l=0, r=10, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Grafik ini dihitung di notebook dari seluruh data, tidak mengikuti filter.")

# ------------------------------------------------------------------ pengiriman
with tab_kirim:
    if terkirim["review_score"].notna().sum() < 50:
        st.warning("Terlalu sedikit order terkirim berulasan pada filter ini untuk dianalisis.")
    else:
        bk = (terkirim.dropna(subset=["review_score", "delay_bucket"])
              .groupby("delay_bucket", observed=True)
              .agg(order=("order_id", "size"), skor=("review_score", "mean"),
                   buruk=("review_score", lambda s: (s <= 2).mean() * 100)).reset_index())
        bk["telat"] = bk["delay_bucket"].astype(str).str.startswith("Telat")
        kiri, kanan = st.columns(2)
        with kiri:
            fig = px.bar(bk, x="delay_bucket", y="buruk", color="telat", color_discrete_map={True: MERAH, False: BIRU},
                         text=bk["buruk"].round(0).astype(int).astype(str) + "%", hover_data={"order": True, "skor": ":.2f", "telat": False},
                         labels={"delay_bucket": "", "buruk": "Ulasan buruk (%)"})
            fig.update_layout(title="Porsi ulasan buruk menurut selisih tiba terhadap estimasi", showlegend=False,
                              height=420, yaxis_range=[0, 100], margin=dict(l=0, r=10, t=50, b=0))
            st.plotly_chart(fig, width="stretch")
        with kanan:
            fig = px.bar(bk, x="delay_bucket", y="skor", color="telat", color_discrete_map={True: MERAH, False: BIRU},
                         text=bk["skor"].round(2).astype(str), labels={"delay_bucket": "", "skor": "Rata-rata skor ulasan"})
            fig.update_layout(title="Rata-rata skor ulasan", showlegend=False, height=420, yaxis_range=[0, 5],
                              margin=dict(l=0, r=10, t=50, b=0))
            st.plotly_chart(fig, width="stretch")

    min_order = st.slider("Minimal order terkirim per negara bagian", 100, 1000, 500, step=50)
    w = (terkirim.groupby("customer_state")
         .agg(order=("order_id", "size"), terlambat=("is_late", "sum"), pct_telat=("is_late", "mean"),
              lama_kirim=("delivery_days", "mean"), skor=("review_score", "mean"), jarak_km=("distance_km", "median"))
         .reset_index())
    w = w[w["order"] >= min_order].copy()
    if w.empty:
        st.info("Tidak ada negara bagian yang memenuhi batas minimal order pada filter ini.")
    else:
        w["pct_telat"] *= 100
        kiri, kanan = st.columns(2)
        with kiri:
            ws = w.sort_values("pct_telat")
            fig = px.bar(ws, x="pct_telat", y="customer_state", orientation="h", color_discrete_sequence=[BIRU],
                         hover_data={"order": True, "terlambat": True, "lama_kirim": ":.1f"},
                         labels={"pct_telat": "Order terlambat (%)", "customer_state": ""})
            rata = terkirim["is_late"].mean() * 100
            fig.add_vline(x=rata, line_dash="dash", line_color="black", annotation_text=f"rata-rata {rata:.1f}%")
            fig.update_layout(title="Persentase order terlambat per negara bagian", height=460, margin=dict(l=0, r=10, t=50, b=0))
            st.plotly_chart(fig, width="stretch")
        with kanan:
            fig = px.scatter(w, x="jarak_km", y="lama_kirim", size="order", text="customer_state",
                             color_discrete_sequence=[BIRU],
                             labels={"jarak_km": "Median jarak penjual-pembeli (km)", "lama_kirim": "Rata-rata lama kirim (hari)"})
            fig.update_traces(textposition="top right")
            fig.update_layout(title="Jarak vs lama kirim (ukuran titik = jumlah order)", height=460, margin=dict(l=0, r=10, t=50, b=0))
            st.plotly_chart(fig, width="stretch")
        st.dataframe(w.sort_values("pct_telat", ascending=False).round(2).rename(columns={
            "customer_state": "negara bagian", "order": "order terkirim", "pct_telat": "% terlambat",
            "lama_kirim": "lama kirim (hari)", "jarak_km": "median jarak (km)"}), hide_index=True, width="stretch")

# ------------------------------------------------------------------ RFM
with tab_pelanggan:
    st.markdown("Segmentasi K-Means (k=4) pada recency, frequency, dan monetary per pelanggan unik. "
                "Dihitung di notebook dari seluruh data, tidak mengikuti filter.")
    seg = rfm_profile.groupby("segmen").agg(
        pelanggan=("n_pelanggan", "sum"), pct_pelanggan=("porsi_pelanggan_%", "sum"),
        pct_pembayaran=("porsi_pendapatan_%", "sum"), recency_median=("recency_median", "mean"),
        belanja_median=("monetary_median", "mean")).reset_index().sort_values("pct_pembayaran")
    kiri, kanan = st.columns(2)
    with kiri:
        lt = seg.melt(id_vars="segmen", value_vars=["pct_pelanggan", "pct_pembayaran"], var_name="ukuran", value_name="persen")
        lt["ukuran"] = lt["ukuran"].map({"pct_pelanggan": "% pelanggan", "pct_pembayaran": "% pembayaran"})
        fig = px.bar(lt, x="persen", y="segmen", color="ukuran", orientation="h", barmode="group",
                     color_discrete_map={"% pelanggan": ABU, "% pembayaran": BIRU}, labels={"persen": "%", "segmen": ""})
        fig.update_layout(title="Porsi pelanggan dan pembayaran per segmen", height=380, margin=dict(l=0, r=10, t=50, b=0), legend_title="")
        st.plotly_chart(fig, width="stretch")
    with kanan:
        fig = px.scatter(rfm_sample, x="recency", y="monetary", color="segmen", opacity=.5, log_y=True,
                         labels={"recency": "Recency (hari sejak order terakhir)", "monetary": "Total belanja (R$, skala log)"})
        fig.update_layout(title="Sampel 6.000 pelanggan", height=380, margin=dict(l=0, r=10, t=50, b=0), legend_title="")
        st.plotly_chart(fig, width="stretch")
    st.dataframe(seg.round(1).rename(columns={
        "pelanggan": "jumlah pelanggan", "pct_pelanggan": "% pelanggan", "pct_pembayaran": "% pembayaran",
        "recency_median": "recency median (hari)", "belanja_median": "belanja median (R$)"}),
        hide_index=True, width="stretch")
    st.caption("97% pelanggan hanya punya satu order, jadi frequency hampir konstan. Segmentasi praktis bekerja pada recency dan monetary.")

# ------------------------------------------------------------------ model
with tab_model:
    st.markdown("Klasifikasi ulasan buruk (skor 1-2) pada order terkirim. Tujuannya menjelaskan faktor penyebab, "
                "bukan memprediksi saat order dibuat, karena lama kirim baru diketahui setelah barang tiba.")
    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.markdown("##### Metrik pada data uji (20%)")
        st.dataframe(metrics.rename(columns={"model": "model"}), hide_index=True, width="stretch")
        st.caption("Tanpa fitur waktu kirim, ROC-AUC turun dari 0,753 ke 0,629. Precision 0,39 berarti sekitar 4 dari 10 order "
                   "yang ditandai benar-benar berulasan buruk.")
    with kanan:
        im = importance.sort_values("penurunan_AUC")
        fig = px.bar(im, x="penurunan_AUC", y="fitur", orientation="h",
                     color=im["fitur"].isin(["delay_days", "delivery_days"]), color_discrete_map={True: MERAH, False: BIRU},
                     labels={"penurunan_AUC": "Penurunan ROC-AUC saat fitur diacak", "fitur": ""})
        fig.update_layout(title="Permutation importance (Random Forest)", showlegend=False, height=420, margin=dict(l=0, r=10, t=50, b=0))
        st.plotly_chart(fig, width="stretch")
    st.markdown("""
Order dengan lebih dari satu barang berulasan buruk jauh lebih sering (11,3% pada satu barang, 34,2% pada empat barang atau lebih)
padahal tidak lebih sering terlambat. Di antara ulasan buruk, 37,0% pada order multi-barang menyebut barang kurang atau datang
sebagian, dibanding 4,3% pada order satu barang (pencarian kata kunci kasar pada komentar).
""")
