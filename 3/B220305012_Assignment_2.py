# Assignment 2: K-Means Clustering using the Mall Customers Dataset
# Name: Md. Anisur Rahman Zihad    ID: B220305012
# Course: Introduction to Data Science
#
# Keep Mall_Customers.xlsx in the same folder as this file, then run:
#     python B220305012_Assignment_2.py
# Required libraries: pandas, matplotlib, scikit-learn, openpyxl

from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save the plots as image files
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).resolve().parent
FIGURES = FOLDER / "figures"
FIGURES.mkdir(exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True})


# ===== Task 1: Load the Dataset =====
data = pd.read_excel(FOLDER / "Mall_Customers.xlsx")

print("Number of samples  :", data.shape[0])
print("Number of features :", data.shape[1])
print("Feature names      :")
for name in data.columns:
    print("   ", name)
print("\nData types:")
print(data.dtypes.to_string())


# ===== Task 2: Data Exploration =====
INCOME = "Annual Income (k$)"
SCORE = "Spending Score (1-100)"

print("First five rows:")
print(data.head().to_string())

# CustomerID is only a serial number, so its statistics mean nothing
details = data.drop(columns="CustomerID")
print("\nDescriptive statistics:")
print(details.describe().round(2).to_string())

print("\nMissing values in each column:")
print(data.isnull().sum().to_string())

print("\nDuplicate records                    :", data.duplicated().sum())
print("Duplicate records without CustomerID :", details.duplicated().sum())

print("\nCorrelation between income and spending score:",
      round(data[INCOME].corr(data[SCORE]), 3))

# Distribution of Age, Annual Income and Spending Score
bin_edges = {"Age": range(15, 76, 5),
             INCOME: range(10, 141, 10),
             SCORE: range(0, 101, 10)}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, (column, edges) in zip(axes, bin_edges.items()):
    ax.hist(data[column], bins=edges, color=BLUE, edgecolor="white")
    mean = data[column].mean()
    ax.axvline(mean, color=ORANGE, linewidth=2)
    ax.annotate(f"Mean = {mean:.2f}", (mean, 42), xytext=(6, 0),
                textcoords="offset points")
    ax.set_title(f"Distribution of {column.split(' (')[0]}")
    ax.set_xlabel(column)
    ax.set_ylim(0, 45)
axes[0].set_ylabel("Number of customers")
fig.tight_layout()
fig.savefig(FIGURES / "fig1_distributions.png", dpi=200)
plt.close(fig)

# Relationship between Annual Income and Spending Score
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.scatter(data[INCOME], data[SCORE], s=42, color=BLUE,
           edgecolor="white", linewidth=0.6)
ax.set(xlabel=INCOME, ylabel=SCORE,
       title="Annual Income vs. Spending Score")
fig.tight_layout()
fig.savefig(FIGURES / "fig2_income_vs_spending.png", dpi=200)
plt.close(fig)


# ===== Task 3: Data Preprocessing =====
# CustomerID is left out because it only identifies the customer
X = data[[INCOME, SCORE]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Shape of X:", X.shape)
print("\nBefore scaling:")
print(X.agg(["mean", "std", "min", "max"]).round(2).to_string())
print("\nAfter scaling:")
scaled = pd.DataFrame(X_scaled, columns=X.columns)
# adding 0 turns a rounded "-0.0" into "0.0"
print((scaled.agg(["mean", "std", "min", "max"]).round(2) + 0).to_string())


# ===== Task 4: Apply K-Means Clustering =====
# n_init=10 tries 10 different starting points and keeps the best result.
# random_state keeps the result the same every time the program runs.
kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)
data["Cluster"] = kmeans.fit_predict(X_scaled)

print("First five rows with the cluster label:")
print(data.head().to_string())
print("\nNumber of customers in each cluster:")
print(data["Cluster"].value_counts().sort_index().to_string())

# Check whether scaling changed the groups on this dataset.
# A score of 1 means both versions gave exactly the same groups.
unscaled = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(X)
print("\nAgreement between scaled and unscaled clustering:",
      round(adjusted_rand_score(data["Cluster"], unscaled), 3))


# ===== Task 5: Find the Best Value of K =====
k_values = range(2, 11)
wcss = []
silhouette = []
for k in k_values:
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    wcss.append(model.inertia_)
    silhouette.append(silhouette_score(X_scaled, model.labels_))

elbow = pd.DataFrame({"K": k_values, "WCSS": wcss})
elbow["Drop in WCSS"] = -elbow["WCSS"].diff()
elbow["Silhouette"] = silhouette
print(elbow.round({"WCSS": 2, "Drop in WCSS": 2, "Silhouette": 3})
      .to_string(index=False, na_rep="-"))

best_k = 5        # the elbow seen in the graph below
print("\nSelected value of K:", best_k)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(k_values, wcss, color=BLUE, linewidth=2, marker="o", markersize=7)
elbow_wcss = wcss[k_values.index(best_k)]
ax.scatter(best_k, elbow_wcss, s=190, facecolor="none",
           edgecolor=ORANGE, linewidth=2.5, zorder=3)
ax.annotate(f"Elbow at K = {best_k}\nWCSS = {elbow_wcss:.2f}",
            xy=(best_k, elbow_wcss), xytext=(5.6, 135),
            arrowprops={"arrowstyle": "-", "color": "#555555",
                        "shrinkB": 9})
ax.set(xlabel="Number of clusters (K)", ylabel="WCSS",
       title="Elbow Method: K vs. WCSS", xticks=list(k_values),
       ylim=(0, 290))
ax.grid(axis="y", color="#e6e6e6")
fig.tight_layout()
fig.savefig(FIGURES / "fig3_elbow_method.png", dpi=200)
plt.close(fig)


# ===== Task 6: Visualize the Clusters =====
final_model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
data["Cluster"] = final_model.fit_predict(X_scaled)

# Change the centroids back from scaled values to k$ and score
centroids = pd.DataFrame(
    scaler.inverse_transform(final_model.cluster_centers_),
    columns=[INCOME, SCORE])
print("Cluster centroids in original units:")
print(centroids.round(2).to_string())

colors = ["#2a78d6", "#e87ba4", "#1baf7a", "#eda100", "#4a3aa7"]
shapes = ["o", "s", "^", "D", "v"]

fig, ax = plt.subplots(figsize=(8.5, 6))
for c in range(best_k):
    group = data[data["Cluster"] == c]
    ax.scatter(group[INCOME], group[SCORE], s=48, color=colors[c],
               marker=shapes[c], edgecolor="white", linewidth=0.6,
               label=f"Cluster {c} ({len(group)} customers)")
    # write the cluster name just above its highest point
    ax.text(group[INCOME].mean(), group[SCORE].max() + 3, f"Cluster {c}",
            ha="center", weight="bold")
ax.scatter(centroids[INCOME], centroids[SCORE], s=230, marker="X",
           color="black", edgecolor="white", linewidth=1.5,
           label="Centroid", zorder=3)
ax.set(xlabel=INCOME, ylabel=SCORE,
       title=f"Customer Segments from K-Means (K = {best_k})", ylim=(-5, 108))
ax.legend(frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, -0.12), ncol=3)
fig.tight_layout()
fig.savefig(FIGURES / "fig4_clusters.png", dpi=200)
plt.close(fig)


# ===== Task 7: Analyze the Clusters =====
summary = data.groupby("Cluster")[["Age", INCOME, SCORE]].mean()
summary.columns = ["Average Age", "Average Annual Income",
                   "Average Spending Score"]
print(summary.round(2).to_string())

# Age was not used for clustering, so its range is checked separately
print("\nYoungest and oldest customer in each cluster:")
print(data.groupby("Cluster")["Age"].agg(["min", "max"]).to_string())
