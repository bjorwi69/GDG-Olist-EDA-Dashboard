# Olist E-Commerce: dari data ke insight

Analisis data end-to-end atas Brazilian E-Commerce Public Dataset by Olist (2016–2018): persiapan data, EDA, visualisasi, machine learning sebagai pendukung, dan dashboard Streamlit. Proyek ini mengerjakan studi kasus *From Data to Insight: Exploratory Data Analysis for Decision Making*.

- Nama: Muhammad Rofiuddin
- Notebook: [`ML_Muhammad_Rofiuddin.ipynb`](ML_Muhammad_Rofiuddin.ipynb)

## Dataset

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle), sembilan tabel CSV: order, item order, pembayaran, ulasan, produk, penjual, pelanggan, geolokasi, dan terjemahan kategori. Mencakup 99.441 order dari September 2016 sampai Oktober 2018. Hanya Januari 2017 sampai Agustus 2018 yang datanya utuh.

## Pertanyaan bisnis

1. Kategori produk mana yang menyumbang pendapatan terbesar, dan bagaimana tren penjualan bulanannya?
2. Seberapa besar keterlambatan pengiriman menurunkan kepuasan pelanggan, dan di mana masalahnya paling parah?
3. Seberapa sering pelanggan berbelanja lagi, dan apakah pengalaman pengiriman pertama berpengaruh?

## Struktur repositori

```
.
├── ML_Nama_Kamu.ipynb      # notebook analisis (sudah berisi output)
├── dashboard.py            # aplikasi Streamlit
├── requirements.txt
├── dashboard_data/         # data olahan yang dibaca dashboard (dibuat oleh notebook)
├── images/                 # grafik hasil notebook
└── data/raw/               # taruh CSV Olist di sini (tidak ikut di-commit)
```

## Cara menjalankan

```bash
pip install -r requirements.txt

# 1) Notebook
jupyter notebook ML_Muhammad_Rofiuddin.ipynb

# 2) Dashboard
streamlit run dashboard.py
```

## Ringkasan insight

**Penjualan.** 8 dari 74 kategori menghasilkan separuh pendapatan (R\$ 13,49 juta dari harga item). Tiga teratas: `health_beauty` (9,3%), `watches_gifts` (8,9%), `bed_bath_table` (7,7%). Pendapatan bulanan naik dari sekitar R\$ 0,12 juta (Jan 2017) ke R\$ 1,00 juta (Nov 2017), lalu mendatar di R\$ 742–994 ribu per bulan sampai Agustus 2018. Pertumbuhan Jan–Agu 2018 terhadap 2017 memang +138%, tetapi basis 2017 kecil dan rata-rata Jun–Agu 2018 lebih rendah 12,7% daripada Mar–Mei.

**Pengiriman dan kepuasan.** 8,1% order terlambat. Porsi ulasan buruk (skor 1–2) berada di 9–11% bila order tiba lebih awal, 18,9% bila telat 0–3 hari, 59,8% bila telat 3–7 hari, dan 76,3% bila telat lebih dari 7 hari. Keterlambatan tertinggi di MA, CE, BA, dan RJ. RJ tidak bisa dijelaskan jarak: jaraknya setara PR dan MG, tetapi keterlambatannya sekitar dua setengah kali lipat. SP dan RJ memuat 51,8% dari seluruh order terlambat.

**Retensi.** 3,04% pelanggan berbelanja lebih dari sekali. Pelanggan yang order pertamanya terlambat kembali 3,23% dibanding 4,09% (chi-square, p = 0,006), selisih kecil. Segmen K-Means "Lama, belanja besar" berisi 34,0% pelanggan tetapi 61,1% total pembayaran.

**Machine learning.** Klasifikasi ulasan buruk dengan Random Forest mencapai ROC-AUC 0,753 pada data uji (Logistic Regression 0,737). Tanpa fitur waktu kirim, AUC turun ke 0,629. Fitur terpenting setelah waktu kirim adalah jumlah barang per order: ulasan buruk 11,3% pada order satu barang dan 34,2% pada order empat barang atau lebih, padahal order multi-barang lebih jarang terlambat. Di antara ulasan buruk, 37,0% pada order multi-barang menyebut barang kurang atau datang sebagian (pencarian kata kunci kasar), dibanding 4,3% pada order satu barang.

## Keterbatasan

- Jarak dihitung dari titik tengah kode pos, bukan dari alamat.
- Dataset tidak memuat kampanye, kurir, atau pembelian di luar platform. Penyebab lonjakan November 2017, anomali RJ, dan rendahnya retensi baru berupa hipotesis.
- Model klasifikasi memakai lama kirim yang baru diketahui setelah barang tiba, jadi ia menjelaskan penyebab dan tidak bisa memprediksi saat order dibuat.
- 97% pelanggan hanya punya satu order, sehingga segmentasi RFM praktis bekerja pada recency dan monetary.
