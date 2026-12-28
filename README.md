# Introduction to Data Science — Assignments

Coursework portfolio for **Introduction to Data Science** (Department of Computer Science and Engineering, **Jagannath University**).

| Field | Details |
| :--- | :--- |
| **Student** | Md. Anisur Rahman Zihad (`B220305012`) |
| **Instructor** | Prof. Dr. Md. Manowarul Islam |
| **University** | Jagannath University, Department of CSE |
| **Semester** | 3rd Year, 2nd Semester |

---

## Repository Contents

| Folder | Topic | Code / Notebook | Dataset | Key Results |
| :--- | :--- | :--- | :--- | :--- |
| [`1/`](./1) | **Data Preprocessing for Machine Learning** | `1/B220305012.ipynb` | E-Commerce Customer Churn (`customers_crm_raw.csv`, `transactions_activity_raw.csv`) | Pre-split leakage inflated KNN AUC by **+7.99 pp**. Full pipeline boosted Test ROC-AUC across all 4 models (LR **0.7892**, RF **0.7725**, SVM **0.7469**, KNN **0.7183**) |
| [`2/`](./2) | **Multiple Linear Regression** | `2/B220305012_Assignment_1.py` | `2/Advertising.xlsx` (200 rows) | Test **R² = 0.8994** (Train 0.8957), **MAE = 1.4608**, **RMSE = 1.7816**; Sales for `(150, 25, 20)` = **14.47** |
| [`3/`](./3) | **K-Means Clustering** | `3/B220305012_Assignment_2.py` | `3/Mall_Customers.xlsx` (200 rows) | Optimal **K = 5** (Elbow WCSS = **65.57**, Silhouette = **0.555**, scaled vs. unscaled ARI = **1.0**) |
| [`4/`](./4) | **KNN Classification** | `4/B220305012_Assignment_3.py` | `load_iris()` & `4/Iris.xlsx` (150 rows) | `K = 5`: **93.33%** acc (`F1 = 0.9327`); Best `K = 7`: **96.67%** test acc (5×20 CV = **0.9462**) |

---

## Assignment Summaries

### 1. Data Preprocessing for Machine Learning (`1/`)
End-to-end, leak-free preprocessing workflow combining schema matching, deduplication, mixed-format timestamp parsing, stratified **70/15/15** splitting *before* statistical fitting, column deletion (`>60%` missing), constant domain imputation, missingness indicator flags, **Mean / Median / KNN / MICE** imputation benchmarks, **Z-Score vs. IQR Winsorization**, **Ordinal / One-Hot / Target / Feature Hashing** encoding, interaction/polynomial/cyclical sine-cosine/binning feature engineering, scaling comparison (`StandardScaler` vs. `MinMaxScaler`), **SelectKBest & PCA** reduction (`10` PCs retain `94.3%` variance), and an automated scikit-learn `ColumnTransformer` + `Pipeline`.

| Model | Before ROC-AUC | After ROC-AUC | Before F1 | After F1 |
| :--- | :---: | :---: | :---: | :---: |
| KNN (`k=11`) | 0.5268 | **0.7183** | 0.1505 | **0.3725** |
| Logistic Regression | 0.6729 | **0.7892** | 0.3654 | **0.5528** |
| SVM (RBF Kernel) | 0.4913 | **0.7469** | 0.0000 | **0.4954** |
| Random Forest | 0.7053 | **0.7725** | 0.3093 | **0.4486** |

> **Note:** The raw CSV datasets are stored in `1/B220305012 data set/data set B220305012/`. Copy them into `1/data/` before re-running `1/B220305012.ipynb`.

### 2. Multiple Linear Regression (`2/`)
Predicts `Sales` from `TV`, `Radio`, and `Newspaper` advertising budgets (`80/20` train/test split, `random_state=42`).

- **Equation:** `Sales = 2.9791 + 0.0447(TV) + 0.1892(Radio) + 0.0028(Newspaper)`
- **Key metrics:** `MAE = 1.4608`, `MSE = 3.1741`, `RMSE = 1.7816`, Test `R² = 0.8994`, Train `R² = 0.8957`
- **Finding:** `TV` has the strongest correlation (`r = 0.782`) and 1-SD impact (`3.776`), while `Radio` has the largest per-unit slope (`0.1892`). `Newspaper` adds negligible signal once TV and Radio are included.

### 3. K-Means Clustering (`3/`)
Segments 200 mall customers by `Annual Income (k$)` and `Spending Score (1-100)` using `StandardScaler` and `KMeans(n_init=10, random_state=42)`.

- **Optimal K = 5:** WCSS drops sharply from `108.92` (`K=4`) to `65.57` (`K=5`), then flattens (`55.06` at `K=6`); Silhouette Score peaks at **`0.555`**.
- **Segments:** Cluster 0 — Average (81), Cluster 1 — High Income / High Spending (39), Cluster 2 — Low Income / High Spending (22), Cluster 3 — High Income / Low Spending (35), Cluster 4 — Low Income / Low Spending (23).

### 4. KNN Classification (`4/`)
Classifies the balanced Iris dataset (50 samples per species) using stratified `80/20` splitting and train-only `StandardScaler`.

- **`K = 5`:** Accuracy `0.9333` (28/30), macro Precision `0.9444`, Recall `0.9333`, F1-score `0.9327`. Both misclassifications were `virginica` predicted as `versicolor` (3–2 neighbor votes).
- **Best `K = 7`:** Six values (`1, 7, 9, 11, 13, 15`) tied at `0.9667` test accuracy (29/30); `K = 7` won the tie via 5-fold × 20 repeated stratified CV (`0.9462`).
- **New sample prediction:** `[5.1, 3.5, 1.4, 0.2]` → **`setosa`** (7/7 neighbors unanimous).

---

## How to Run Locally

```bash
git clone https://github.com/zihad501501/intro-to-data-science-assignments.git
cd intro-to-data-science-assignments

pip install -r requirements.txt

# Run Python script assignments
python 2/B220305012_Assignment_1.py
python 3/B220305012_Assignment_2.py
python 4/B220305012_Assignment_3.py

# Run Assignment 1 notebook (copy raw CSVs into 1/data/ first)
jupyter notebook 1/B220305012.ipynb
```

---

## Tech Stack

- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `openpyxl`, `jupyter`
