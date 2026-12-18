# Proyek UAS Statistik — Topik 03: Komparasi Efisiensi Komputasi Numerik di Python (2 Skala Input)

**Mata Kuliah:** Statistik (PIF251314 / 3 SKS) — Semester 3, TA 2026/2027  
**Program Studi:** Teknik Informatika, Fakultas Sains dan Teknologi, UIN Sultan Syarif Kasim Riau  
**Topik:** Komparasi Efisiensi Komputasi Numerik di Python (`For-Loop Native` vs. `List Comprehension` vs. `NumPy Vectorization`) pada Skala 1 ($N = 100.000$) dan Skala 2 ($N = 1.000.000$), masing-masing $n = 30$ pengulangan.

---

## 1. Identitas Tim & Pembagian Peran (Kelompok 4 Orang)

| Anggota | Nama Lengkap | NIM | Peran (Sesuai Lembar Kerja 4 Orang) | Fokus Tugas & Modul Terkait |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Shelfia Rahmadani** | `12550120335` | Benchmark & Data Engineer | Validasi protokol benchmark, integritas struktur data, ekspor CSV, & repositori (`src/data_engineering/`) |
| **2** | **Dian Fajar** | `12550111178` | Statistical Analyst | Uji asumsi (Shapiro-Wilk & Levene), uji utama (Kruskal-Wallis / ANOVA), & uji lanjut pairwise (`src/analysis/inferential.py`) |
| **3** | **M. Musthofa Masyhur** | `12550111055` | Technical Writer & Interpreter | Dampak praktis (% hemat waktu, faktor *speedup*, *effect size* Cohen's $d$, $\varepsilon^2$, $\eta^2$) & laporan ilmiah (`src/analysis/practical_impact.py`) |
| **4** | **M. Hasnul Abdy Irman** | `12550111175` | EDA, Viz & Reproducibility | Statistik deskriptif, 95% CI, deteksi *outlier* IQR, visualisasi publikasi 300 DPI, & konsistensi 2 skala (`src/analysis/descriptive.py`, `scalability.py`, `src/visualization/`) |

---

## 2. Arsitektur Proyek (Object-Oriented Programming)

Proyek ini disusun secara modular dengan paradigma **Object-Oriented Programming (OOP)**—memisahkan tanggung jawab (*Single Responsibility Principle*), menggunakan **Dataclasses** sebagai kontrak data terstruktur, serta **Strategy Pattern** (`BenchmarkStrategy`) pada modul referensi *benchmark*:

```text
uas-statistik-topik03-benchmark/
├── data/
│   ├── raw/
│   │   └── Topik03_Numerik_Python_2Skala_Mahasiswa.xlsx   # Dataset mentah resmi dari dosen
│   └── processed/                                          # Hasil ekspor otomatis dataset bersih (.csv)
│       ├── skala1_100k_clean.csv
│       ├── skala2_1m_clean.csv
│       └── combined_long_clean.csv
├── src/
│   ├── config.py                     # ProjectConfig, ScaleConfig, TeamMember (konfigurasi terpusat)
│   ├── models/
│   │   └── results.py                # Dataclasses OOP untuk seluruh hasil validasi & analisis
│   ├── data_engineering/
│   │   ├── loader.py                 # DatasetLoader: pembacaan Excel 2 skala & ekspor CSV
│   │   ├── validator.py              # DataValidator: cek n=30, null, duplikasi Run, tipe & nilai > 0
│   │   └── benchmark_runner.py       # Strategy Pattern (ForLoop, ListComp, NumPy) + info OS/CPU
│   ├── analysis/
│   │   ├── descriptive.py            # DescriptiveAnalyzer: 13 metrik, 95% CI, CV%, & outlier IQR
│   │   ├── inferential.py            # InferentialAnalyzer: Shapiro-Wilk, Levene, Kruskal-Wallis/ANOVA, Pairwise & Sensitivitas
│   │   ├── practical_impact.py       # PracticalImpactAnalyzer: % hemat, speedup, Cohen's d, ε², η²
│   │   └── scalability.py            # CrossScaleAnalyzer: konsistensi keputusan, tren 10x, & CV%
│   ├── visualization/
│   │   └── plotter.py                # BenchmarkVisualizer: 6 grafik PNG 300 DPI siap laporan
│   └── reporting/
│       ├── console_reporter.py       # ConsoleReporter: ringkasan eksekusi rapi di terminal
│       ├── excel_filler.py           # ExcelWorksheetFiller: isi otomatis salinan Lembar_Kerja_4_Orang
│       └── exporter.py               # ResultExporter: ekspor tabel CSV & JSON lengkap
├── outputs/
│   ├── figures/                      # 6 grafik resolusi 300 DPI (.png)
│   └── reports/                      # Tabel hasil (.csv), ringkasan (.json), & Excel terisi (.xlsx)
├── tests/
│   └── test_pipeline.py              # Unit test OOP (unittest) untuk seluruh modul analisis
├── main.py                           # BenchmarkAnalysisPipeline (entry point CLI)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 3. Cara Instalasi & Menjalankan Proyek

Pastikan Python **3.10+** sudah terpasang di komputer Anda.

### a. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### b. Menjalankan Pipeline Analisis Lengkap
```bash
python main.py
```
Perintah ini akan secara otomatis:
1. Memvalidasi kedua sheet dataset (`Data_Skala1_100k` & `Data_Skala2_1M`) dan mengekspor salinan bersihnya ke `data/processed/`.
2. Menghitung seluruh statistik deskriptif, 95% CI, *outlier* IQR, uji asumsi (Shapiro-Wilk & Levene), uji hipotesis (Kruskal-Wallis + pembanding ANOVA), uji lanjut (*Pairwise* `Comp vs. Loop` + *Post-hoc* Bonferroni & Tukey HSD), uji sensitivitas tanpa *outlier*, *effect size*, serta konsistensi lintas skala.
3. Menghasilkan **6 gambar grafik 300 DPI** di `outputs/figures/`.
4. Mengekspor seluruh tabel `.csv`, ringkasan `.json`, dan **salinan Excel yang sudah terisi lengkap dengan rumus Excel dinamis** di `outputs/reports/Topik03_Numerik_Python_2Skala_TERISI.xlsx`.

### c. Menjalankan Uji Protokol Benchmark Langsung (Opsional)
```bash
python main.py --run-live-benchmark --live-runs 5
```
*(Ganti `--live-runs 30` jika ingin menjalankan replikasi penuh 30 kali pengulangan pada komputer lokal.)*

### d. Menjalankan Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## 4. Ringkasan Temuan Utama

| Aspek Evaluasi | Skala 1 ($N = 100.000$) | Skala 2 ($N = 1.000.000$) |
| :--- | :--- | :--- |
| **Mean For-Loop / List Comp / NumPy** | `14,63 ms` / `11,06 ms` / `0,434 ms` | `148,84 ms` / `112,29 ms` / `3,784 ms` |
| **Outlier IQR Terdeteksi** | 1 pada For-Loop (Run 19 = `12,60 ms`) | 3 pada For-Loop (Run 9, 16, 17) |
| **Uji Normalitas (Shapiro-Wilk)** | Ketiga metode Normal ($p > 0{,}05$) | For-Loop Tidak Normal ($p = 2{,}29 \times 10^{-5}$) |
| **Uji Homogenitas (Levene)** | Tidak Homogen ($p = 1{,}26 \times 10^{-7}$) | Tidak Homogen ($p = 3{,}49 \times 10^{-5}$) |
| **Uji Utama Dipilih & Keputusan** | **Kruskal-Wallis** ($H = 79{,}1241; p = 6{,}58 \times 10^{-18}$) → **Tolak $H_0$** | **Kruskal-Wallis** ($H = 79{,}1248; p = 6{,}58 \times 10^{-18}$) → **Tolak $H_0$** |
| **Pairwise (`Comp` vs. `Loop`)** | Wilcoxon $W = 0{,}00; p = 1{,}86 \times 10^{-9}$ (**Tolak $H_0$**) | Wilcoxon $W = 0{,}00; p = 1{,}86 \times 10^{-9}$ (**Tolak $H_0$**) |
| **Penghematan Waktu (NumPy vs. Loop)** | **97,03%** (Comp vs. Loop hemat 24,39%) | **97,46%** (Comp vs. Loop hemat 24,55%) |
| **Faktor Speedup (NumPy vs. Loop)** | **33,71× lebih cepat** | **39,34× lebih cepat** (**+16,69%** saat data naik 10×) |

---

## 5. Daftar Grafik Siap Laporan (`outputs/figures/`)

1. `fig01_histogram_kde_2skala.png` — Distribusi waktu eksekusi (Histogram & kurva KDE) untuk 2 skala × 3 metode.
2. `fig02_qqplot_normalitas_2skala.png` — Inspeksi visual normalitas (*Q-Q Plot*) dilengkapi nilai $W$ dan $p$ Shapiro-Wilk.
3. `fig03_boxplot_perbandingan_2skala.png` — *Boxplot* berdampingan versi **Skala Linear** dan **Skala Logaritmik** untuk menampilkan sebaran & *outlier* dengan jelas.
4. `fig04_mean_95ci_errorbars_2skala.png` — Perbandingan rata-rata dilengkapi *error bars* **95% Confidence Interval** dan anotasi *speedup*.
5. `fig05_scalability_speedup_trend.png` — Rasio kenaikan waktu saat input naik 10× lipat dan penguatan tren *speedup* NumPy.
6. `fig06_variabilitas_cv_perbandingan.png` — Perbandingan konsistensi variabilitas relatif (*Coefficient of Variation* / CV%) lintas skala.
