# Machine Learning — Final Project: Multilingual Speech Recognition

An end-to-end machine learning pipeline for **Multilingual Speech Recognition** (Language Identification & Speaker Gender Classification) using a balanced dataset of **720 audio recordings** across **4 languages** (*German, Italian, Spanish, Korean*) and **2 genders** (*360 Male, 360 Female*).

## Project Workflow & Highlights

### 1. Data Cleaning & Feature Extraction (`Data_Cleaning_and_Feature_Extraction.ipynb`)
* **Dataset:** 720 speech files (180 per language; 90 male and 90 female per language).
* **Audio Preprocessing Pipeline:**
  * Silence trimming (`top_db=30`), resampling to `22,050 Hz`, 5th-order Butterworth bandpass filtering (`80–4000 Hz`), spectral subtraction noise reduction (`noisereduce`), amplitude normalization, and standardization to a fixed **10-second** duration.
* **Acoustic Feature Extraction (54 Features):**
  * 13 MFCCs, 12 Chroma features, Spectral Centroid, Spectral Bandwidth, 7 Spectral Contrast bands, Zero-Crossing Rate (ZCR), RMS Energy, Pitch/F0 (mean & std via YIN), and 16 aggregated Mel-spectrogram features.
* **Dimensionality Reduction:**
  * Standardized features and applied **PCA** (10 components capturing **87.3%** variance), combined with the 13 MFCCs to produce `multilingual_features_processed.csv` (`720 × 26`).

### 2. Supervised Classification (`Classification.ipynb`)
* **Tasks:** 4-class **Language Classification** and binary **Gender Classification** using a stratified 80/20 split (576 train / 144 test).
* **Feature Representations:** Evaluated models on `StandardScaler`, **PCA** (10 components / 93.1% variance for Language; 8 components / 84.2% variance for Gender), and **LDA** (3 components for Language).
* **Models Evaluated (30 Configurations):** SVM (RBF & Linear), Multi-Layer Perceptron (MLP), K-Nearest Neighbors (KNN), Random Forest, Logistic Regression, and Naïve Bayes, including hyperparameter tuning.
* **Top Results:**
  * **Gender Classification:** **100.0% Accuracy (F1: 1.000)** with KNN (Scaled), SVM RBF (Scaled), MLP (Scaled), and MLP (PCA); **99.31%** with Random Forest (Scaled) and SVM RBF (PCA).
  * **Language Classification:** **99.31% Accuracy (F1: 0.9931)** with SVM (RBF/Linear, Scaled), SVM (Tuned), and MLP (Scaled); **98.61%** with SVM RBF (PCA), KNN (`k=5`, Scaled), and Logistic Regression (Scaled/PCA).

### 3. Unsupervised Clustering (`Clustering.ipynb`)
* **Dimensionality Reduction & Visualization:** PCA retaining 95% variance (23 → 12 dimensions, **96.3%** variance) and 2D **t-SNE** projections colored by true language and gender.
* **Cluster Analysis:** Applied K-Means, Agglomerative Clustering, DBSCAN, and Gaussian Mixture Models (GMM).
* **Optimal $k$ & Metrics:** Analyzed using the Elbow Method, Silhouette Analysis (Silhouette Score = **0.2260** at $k=4$), Gap Statistics, Adjusted Rand Index (ARI), and Normalized Mutual Information (NMI).

### 4. Comprehensive Evaluation (`Evaluation.ipynb`)
* Consolidated performance comparisons across all 30 classification configurations (`classification_results_summary.csv`).
* Generated detailed per-class classification reports, confusion matrices (raw counts, normalized, and misclassification-only heatmaps), language similarity analysis, and supervised vs. unsupervised comparisons.

## Repository Structure
* `Data_Cleaning_and_Feature_Extraction.ipynb` — Audio preprocessing, acoustic feature extraction, and PCA pipeline.
* `Classification.ipynb` — Supervised language & gender classification, dimensionality reduction (PCA/LDA), and hyperparameter tuning.
* `Clustering.ipynb` — Unsupervised clustering experiments, t-SNE visualization, and cluster quality analysis.
* `Evaluation.ipynb` — Error analysis, confusion matrices, language similarity, and final model evaluation.
* `multilingual_features_full.csv` / `multilingual_features_processed.csv` / `test_features.csv` — Extracted and processed acoustic feature datasets.
* `classification_results_summary.csv` / `clustering_metrics.csv` / `clustering_results.csv` / `evaluation_summary.csv` / `final_evaluation_report.xlsx` — Experiment logs and final evaluation reports.

## Tools & Libraries
* **Language & Environment:** Python 3, Jupyter Notebook
* **Audio Processing:** `librosa`, `soundfile`, `noisereduce`, `SciPy`
* **Machine Learning & Visualization:** `scikit-learn`, `NumPy`, `Pandas`, `Matplotlib`, `Seaborn`
```[cite: 282, 283, 284, 285, 286]

این متن آماده است و می‌توانید مستقیم در فایل `README.md` ریپازیتوری پروژه نهایی قرار دهید.
