# ML Portfolio Project — Blueprint (RetailIQ)

> **Tujuan dokumen:** cetak biru satu project *nyata* yang kamu (Adli) bangun sendiri (dibantu Antigravity) untuk menutup gap **Machine Learning + ML-in-production** yang muncul berulang di lowongan Data Science / AI / ML yang kamu incar (Calibrax, MoneyLion, Healthway, Infineon, Deloitte, PolicyStreet, dll.). Setelah project ini jadi, **setiap klaim di resume 100% jujur** karena benar-benar kamu kerjakan.
>
> **Aturan main (WAJIB):** Antigravity boleh *menulis kode*, tapi **kamu harus menjalankan, memahami, dan bisa menjelaskan** setiap bagian (kenapa pilih model X, kenapa metrik Y, apa artinya). Interviewer pasti mencecar project ini. Kalau kamu tidak paham satu bagian, jangan diklaim.

---

## 1. Gap yang ditutup (dan kenapa)

| Gap (dari JD nyata) | Muncul di | Ditutup oleh fase |
|---|---|---|
| scikit-learn + **regression, classification, clustering** | Calibrax, MoneyLion, Healthway, Infineon | Fase 2–3 |
| **Evaluasi model yang jujur** (CV, metrik, imbalance) | Calibrax ("evaluate a model honestly") | Fase 2–3 |
| Data cleaning, EDA, **feature engineering** | hampir semua role data | Fase 1 |
| **ML in production**: pipeline, API, deployment, integrasi | Calibrax ("pipelines, APIs, integrations, infrastructure") | Fase 4–5 |
| Dashboard / komunikasi ke non-teknis | Calibrax, PolicyStreet, West Malayan, WeRide | Fase 6 |
| **LLM / AI agent / prompt engineering** | TDC, Acestar, City AI, Deloitte, Xsolla, Lenovo AI | Fase 7 |
| **MLOps** (experiment tracking, CI) | role AI senior/prestisius | Fase 8 |

Satu project = menutup 7 kategori gap. Itu sebabnya ini worth dikerjakan sekali dengan benar.

---

## 2. Konsep project

**Nama (boleh diganti): `RetailIQ` — End-to-End ML & AI Platform for E-Commerce Operations.**

Sistem yang **memprediksi & menjelaskan** hasil operasional e-commerce dari data pesanan mentah, lalu **disajikan sebagai API + dashboard + penjelasan bahasa natural (LLM)**. Bukan sekadar notebook — ini *sistem AI yang jalan*, persis bahasa yang dipakai Calibrax ("make AI actually work at scale").

**Kenapa pakai dataset Olist (rekomendasi):**
- Kamu **sudah punya & paham** datanya (dari project analisis Olist) → start cepat.
- Menceritakan progres matang: *dulu aku menganalisis Olist secara deskriptif (menemukan 96.9% one-time buyer); sekarang aku bangun sistem ML yang memprediksi & mencegahnya.* Ini naik level, bukan mengulang.
- Cukup kaya untuk 3 task ML sekaligus (classification, regression, clustering).

> **Alternatif** kalau mau dataset segar/fintech (biar buka pintu MoneyLion/PolicyStreet/iFAST): Home Credit Default, Telco Churn, atau Lending Club. Struktur blueprint ini tetap sama — tinggal ganti dataset + target. Rekomendasi saya: **mulai dengan Olist** (cepat), lalu kalau mau, kloning struktur untuk dataset fintech sebagai project ke-2.

---

## 3. Tiga task ML (menutup semua "core ML concepts")

| Task | Tipe ML | Target | Fitur (contoh) | Nilai bisnis |
|---|---|---|---|---|
| **Review-risk** | **Classification** (biner) | review_score ≤ 2 (bad review) | telat kirim vs estimasi, freight, harga, kategori, jarak seller-customer, metode bayar | Flag order berisiko bad review → tim CS proaktif |
| **Delivery-time** | **Regression** | jumlah hari pengiriman aktual | jarak, freight, kategori, berat/volume, seller | Estimasi kirim lebih akurat |
| **Customer segmentation** | **Clustering** (unsupervised) | segmen (K-means) | fitur RFM (Recency, Frequency, Monetary) | Segmentasi pelanggan → retensi/marketing |

Tiga task ini **sengaja** dipilih supaya kamu menyentuh classification + regression + clustering (persis yang Calibrax minta) dalam satu project.

---

## 4. Tech stack

- **Bahasa:** Python 3.11
- **Data:** pandas, numpy, **DuckDB** (query cepat CSV/parquet), pyarrow
- **ML:** **scikit-learn** (pipeline, model selection, metrics), **XGBoost** (atau HistGradientBoosting bawaan sklearn), **imbalanced-learn** (SMOTE/class_weight), **SHAP** (interpretability)
- **Serving:** **FastAPI** + Pydantic + Uvicorn
- **Dashboard:** **Streamlit**
- **LLM (fase 7):** OpenAI-compatible API (sama seperti yang sudah kamu pakai di Incident Automation) — mis. via `openai` SDK
- **MLOps (fase 8):** **MLflow** (tracking) + **GitHub Actions** (CI) + **pytest**
- **Container:** **Docker** + docker-compose
- **Kualitas:** ruff (lint), black (format), pytest (test)

---

## 5. Arsitektur

```mermaid
flowchart LR
    A[Raw Olist CSVs] --> B[Data Pipeline<br/>clean + validate + feature engineering]
    B --> C[(Feature Store<br/>parquet / DuckDB)]
    C --> D[ML Training<br/>sklearn pipelines]
    D --> E[(Model Registry<br/>MLflow / joblib)]
    E --> F[FastAPI<br/>/predict endpoints]
    F --> G[Streamlit Dashboard]
    F --> H[LLM Explainer<br/>SHAP -> plain English]
    D -.experiments.-> I[MLflow Tracking]
    F --> J[Docker / docker-compose]
```

---

## 6. Struktur repo

```
retailiq/
├── README.md                  # arsitektur, hasil, cara run, model cards
├── pyproject.toml             # deps + tooling (ruff/black/pytest)
├── docker-compose.yml
├── Dockerfile
├── .github/workflows/ci.yml   # lint + test (fase 8)
├── data/
│   ├── raw/                   # CSV Olist (di-gitignore)
│   └── processed/             # parquet hasil pipeline
├── notebooks/
│   ├── 01_eda.ipynb           # exploratory data analysis
│   └── 02_modeling.ipynb      # eksperimen model
├── src/retailiq/
│   ├── data/                  # loading, cleaning, validation
│   │   ├── load.py
│   │   ├── clean.py
│   │   └── features.py        # feature engineering
│   ├── models/
│   │   ├── train_classifier.py
│   │   ├── train_regressor.py
│   │   ├── train_clustering.py
│   │   └── evaluate.py        # metrik + plot + SHAP
│   ├── api/
│   │   ├── main.py            # FastAPI app
│   │   └── schemas.py         # Pydantic
│   ├── llm/
│   │   └── explainer.py       # LLM narasi dari prediksi + SHAP
│   └── config.py
├── dashboard/
│   └── app.py                 # Streamlit
├── models/                    # artefak model tersimpan (joblib)
├── tests/                     # pytest
└── reports/
    └── figures/               # confusion matrix, ROC, SHAP, dsb.
```

---

## 7. Rencana build bertahap (tiap fase = 1 sesi Antigravity)

> **Tingkatan:**
> **🟢 MVP (Fase 0–3)** = sudah cukup untuk klaim ML jujur di Calibrax (scikit-learn + 3 task + evaluasi + data cleaning/EDA).
> **🔵 Strong (Fase 4–6)** = "end-to-end AI in production" (API + Docker + dashboard) — bahasa persis Calibrax.
> **🟣 Impressive (Fase 7–9)** = LLM + MLOps + polish — bikin menonjol dibanding intern lain.

### Fase 0 — Scaffold 🟢
**Tujuan:** kerangka repo + environment jalan.
**Tugas:** struktur folder di atas, `pyproject.toml` (deps fase awal), README skeleton, `.gitignore` (data/, models/), script `make setup`.
**Definition of Done:** `pip install -e .` sukses; `pytest` jalan (0 test dulu tak apa); repo di GitHub.

### Fase 1 — Data pipeline + EDA 🟢
**Tujuan:** dari CSV mentah → tabel fitur bersih + tervalidasi.
**Tugas:**
- `load.py`: baca 9 tabel Olist (pakai DuckDB/pandas).
- `clean.py`: handle missing, duplikat, tipe data, tanggal; validasi (mis. dengan assertion / pandera).
- `features.py`: join tabel → 1 baris per order/customer; buat fitur (delay = tanggal kirim − estimasi, freight ratio, jarak lat/long seller-customer via haversine, agregasi RFM per customer).
- `notebooks/01_eda.ipynb`: distribusi target, korelasi, missingness, insight singkat.
- Tes: `tests/test_features.py` (bentuk output, tidak ada leakage tanggal masa depan).
**DoD:** `data/processed/features.parquet` tercipta; EDA notebook punya ≥6 visual + kesimpulan; tes hijau.

### Fase 2 — Classification (review-risk) 🟢
**Tujuan:** model klasifikasi + **evaluasi jujur**.
**Tugas:**
- `sklearn` **Pipeline** (ColumnTransformer: OneHot untuk kategori, scaling untuk numerik) → cegah leakage.
- Bandingkan: **baseline (DummyClassifier)** → LogisticRegression → RandomForest → GradientBoosting/XGBoost.
- **Stratified K-Fold CV** + **GridSearchCV/RandomizedSearchCV**.
- Tangani **class imbalance** (`class_weight` atau SMOTE dari imbalanced-learn).
- Metrik: accuracy, **precision/recall/F1**, **ROC-AUC**, PR-AUC; **confusion matrix**; **calibration**.
- **SHAP** feature importance + simpan plot ke `reports/figures/`.
- Simpan model terbaik ke `models/` (joblib) + tulis **model card** (data, target, metrik, keterbatasan).
**DoD:** skrip `train_classifier.py` reproducible (seed); metrik tercetak & tersimpan; SHAP plot ada; model card ditulis.

### Fase 3 — Regression + Clustering 🟢
**Tujuan:** lengkapi 3 tipe ML.
**Tugas:**
- **Regression** (delivery-time): Linear/Ridge → RandomForest/XGBoost regressor; metrik **MAE, RMSE, R²**; residual plot; bandingkan vs baseline (mean).
- **Clustering** (segmentasi): standardize fitur RFM → **K-means**; pilih k via **elbow + silhouette**; profil tiap segmen (tabel rata-rata RFM) + interpretasi bisnis; simpan model + label.
**DoD:** dua skrip reproducible; metrik/plot tersimpan; interpretasi segmen ditulis di README.

### Fase 4 — Serving API (FastAPI) 🔵
**Tujuan:** model bisa dipanggil sebagai layanan.
**Tugas:**
- `api/main.py`: load 3 model saat startup; endpoint `/predict/review-risk`, `/predict/delivery-time`, `/segment/customer`, `/health`.
- `schemas.py`: Pydantic request/response (validasi input).
- Tes API: `tests/test_api.py` (pakai `TestClient`).
**DoD:** `uvicorn` jalan; `/docs` (Swagger) tampil; contoh request sukses; tes hijau.

### Fase 5 — Containerize (Docker) 🔵
**Tujuan:** deploy-ready.
**Tugas:** `Dockerfile` (multi-stage), `docker-compose.yml` (service api + dashboard); dokumentasikan `docker compose up`.
**DoD:** `docker compose up` menyalakan API (dan dashboard) tanpa error.

### Fase 6 — Dashboard (Streamlit) 🔵
**Tujuan:** komunikasi ke non-teknis (persis "walk a non-technical stakeholder").
**Tugas:** `dashboard/app.py` — form input → panggil API → tampilkan prediksi + **penjelasan SHAP** + metrik model + eksplorasi segmen. Tambah screenshot ke README.
**DoD:** dashboard jalan lokal & via Docker; screenshot di README.

### Fase 7 — LLM Explainer 🟣 (menutup gap AI-agent)
**Tujuan:** ubah output model + SHAP jadi **narasi bahasa natural + rekomendasi aksi**.
**Tugas:** `llm/explainer.py` — ambil prediksi + top SHAP features → prompt ke model OpenAI-compatible → keluarkan penjelasan singkat + saran tindakan. Endpoint `/explain`. **Prompt engineering** yang rapi (system prompt, guardrail supaya tak mengarang di luar data).
**DoD:** endpoint `/explain` mengembalikan penjelasan konsisten; prompt terdokumentasi.

### Fase 8 — MLOps 🟣
**Tujuan:** rigor produksi.
**Tugas:** integrasi **MLflow** (log params/metrics/artifacts tiap training run); **GitHub Actions** CI (ruff + pytest saat push). Opsional: DVC untuk data/model versioning.
**DoD:** MLflow UI menampilkan beberapa run terbanding; badge CI hijau di README.

### Fase 9 — Polish & README 🟣
**Tujuan:** first impression kuat (reviewer pasti klik README).
**Tugas:** README lengkap: 1-paragraf pitch, diagram arsitektur (mermaid di atas), cara run (lokal + Docker), **tabel hasil** (metrik tiap model), screenshot dashboard, **model cards**, keterbatasan & next steps. Rapikan commit history.
**DoD:** README bisa dipahami orang non-teknis dalam 2 menit; semua "cara run" benar-benar jalan dari clean clone.

---

## 8. Checklist "evaluasi model yang jujur" (yang Calibrax cari)

- [ ] Baseline dulu (Dummy) sebelum klaim model bagus.
- [ ] Train/validation/test split **atau** cross-validation (stratified untuk klasifikasi).
- [ ] Tidak ada **data leakage** (fitur masa depan, scaling sebelum split, target bocor).
- [ ] Metrik sesuai konteks (imbalance → jangan andalkan accuracy; pakai F1/ROC-AUC/PR-AUC).
- [ ] Confusion matrix + interpretasi error (false positive vs false negative mana yang mahal).
- [ ] Interpretability (SHAP/feature importance) — bisa jelaskan *kenapa* model memutuskan.
- [ ] Keterbatasan ditulis jujur (bias data, generalisasi, ukuran sampel).
- [ ] Reproducible (random_state, requirements terkunci).

Ini juga **daftar pertanyaan interview** yang harus kamu kuasai.

---

## 9. Yang bisa kamu klaim JUJUR setelah project jadi

**Resume bullet (setelah MVP Fase 0–3):**
- Built an end-to-end machine learning system on a ~99K order e-commerce dataset: engineered features from 9 relational tables and trained scikit-learn models for review-risk classification, delivery-time regression, and customer segmentation (K-means).
- Evaluated models rigorously with stratified cross-validation and GridSearchCV across Logistic Regression, Random Forest, and Gradient Boosting; reported ROC-AUC, precision/recall, and SHAP feature importance, and handled class imbalance.

**Tambahan (setelah Fase 4–7):**
- Served the models as a FastAPI REST API, containerized with Docker, and built a Streamlit dashboard for non-technical users to explore predictions and explanations.
- Added an OpenAI-compatible LLM layer that turns model outputs and SHAP values into plain-English explanations and recommended actions.

**Skill baru yang jadi jujur:** scikit-learn, Machine Learning (classification, regression, clustering), model evaluation, feature engineering, SHAP, FastAPI, MLflow, Streamlit, ML pipelines, MLOps.

---

## 10. Setelah jadi → colok ke "pabrik" lamaran

1. Update **arsenal** di `_START-HERE.md` §5 + `_new-application.py` (tambah RetailIQ sebagai project ML/DS).
2. Update baris skill template (versi data) supaya `scikit-learn, Machine Learning, MLOps` masuk.
3. **Rebuild Calibrax** jadi 🟢 (versi data, lead RetailIQ) + perkuat semua lamaran AI/DS/ML lain.
4. Tambah repo ke GitHub + pin (biar ikut tampil di profil seperti Incident & Olist).

---

## 11. Prompt awal untuk Antigravity (Fase 0)

> Paste ini ke Antigravity untuk mulai. Lanjutkan per fase dengan menyalin "Tujuan/Tugas/DoD" tiap fase di atas.

```
Buatkan scaffold project Python bernama "retailiq": sistem ML end-to-end untuk data
e-commerce Olist. Buat struktur folder berikut [tempel struktur dari bagian 6],
pyproject.toml dengan dependency awal (pandas, numpy, duckdb, pyarrow, scikit-learn,
jupyter, pytest, ruff, black), README skeleton dengan judul + 1 paragraf tujuan, dan
.gitignore yang mengabaikan data/raw, data/processed, models/, dan artefak Python.
Pastikan `pip install -e .` berhasil dan `pytest` bisa dijalankan (boleh 0 test).
Jangan buat logika ML dulu — hanya kerangka. Jelaskan setiap file yang kamu buat.
```

---

**Estimasi effort (dengan Antigravity):** MVP (Fase 0–3) realistis 1–2 hari fokus; versi Strong +1 hari; Impressive +1–2 hari. Kamu bisa berhenti di MVP dulu (sudah cukup untuk Calibrax) lalu lanjut bertahap.
