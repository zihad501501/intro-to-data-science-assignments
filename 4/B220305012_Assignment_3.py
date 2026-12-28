# Assignment 3: KNN Classification using the Iris Dataset
# Name: Md. Anisur Rahman Zihad    ID: B220305012
# Course: Introduction to Data Science
#
# Keep Iris.xlsx in the same folder as this file, then run:
#     python B220305012_Assignment_3.py
# Required libraries: pandas, matplotlib, seaborn, scikit-learn, openpyxl

from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save the plots as image files
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).resolve().parent
FIGURES = FOLDER / "figures"
FIGURES.mkdir(exist_ok=True)

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True})


# ===== Task 1: Load the Dataset =====
iris = load_iris(as_frame=True)
classes = list(iris.target_names)

# Shorter column names for the printed tables (all values are in cm)
features = [name.replace(" (cm)", "") for name in iris.feature_names]
data = iris.data.set_axis(features, axis=1)
data["species"] = iris.target.map(dict(enumerate(classes)))

print("Number of samples  :", iris.data.shape[0])
print("Number of features :", iris.data.shape[1])
print("Feature names      :")
for name in iris.feature_names:
    print("   ", name)
print("Target names       :")
for number, name in enumerate(classes):
    print("   ", number, "=", name)


# ===== Task 2: Data Exploration =====
print("First five rows:")
print(data.head().to_string())

print("\nDescriptive statistics:")
print(data.describe().round(2).to_string())

print("\nMissing values in each column:")
print(data.isnull().sum().to_string())

print("\nSamples in each class:")
print(data["species"].value_counts().to_string())

print("\nSmallest and largest petal size in each class:")
print(data.groupby("species")[["petal length", "petal width"]]
      .agg(["min", "max"]).to_string())

print("\nDuplicate records:", data.duplicated().sum())

# Compare the Scikit-learn copy with the Iris.xlsx file
excel = pd.read_excel(FOLDER / "Iris.xlsx")
print("\nValues that differ from Iris.xlsx:")
for name, column in zip(features, excel.columns[1:5]):
    for row in data.index[data[name] != excel[column]]:
        print(f"   row {row}, {name}: {data.loc[row, name]}"
              f" (Excel file: {excel.loc[row, column]})")

# Pair plot of the four features, colored by species
grid = sns.pairplot(data, hue="species", height=1.9,
                    palette=[BLUE, ORANGE, GREEN], markers=["o", "s", "^"],
                    plot_kws={"s": 26, "linewidth": 0.4})
sns.move_legend(grid, "upper center", bbox_to_anchor=(0.46, 0.0),
                ncol=3, title=None)
grid.savefig(FIGURES / "fig1_pair_plot.png", dpi=200)
plt.close("all")


# ===== Task 3: Data Preprocessing =====
X = data[features]
y = iris.target

# stratify=y keeps the three species equally represented in both parts.
# random_state keeps the split the same every time the program runs.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)

# Fit on the training data only, so nothing is learned from the test data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training data:", X_train.shape)
print("Testing data :", X_test.shape)
print("Test samples per class:", y_test.value_counts().sort_index().tolist())

print("\nTraining data before scaling:")
print(X_train.agg(["mean", "std"]).round(2).to_string())
print("\nTraining data after scaling:")
scaled = pd.DataFrame(X_train_scaled, columns=features)
# adding 0 turns a rounded "-0.0" into "0.0"
print((scaled.agg(["mean", "std"]).round(2) + 0).to_string())


# ===== Task 4: Apply KNN Classification =====
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

results = X_test.copy()
results["actual"] = [classes[i] for i in y_test]
results["predicted"] = [classes[i] for i in y_pred]
print("First five test predictions:")
print(results.head().to_string())

wrong = results["actual"] != results["predicted"]
print("\nCorrect predictions:", (~wrong).sum(), "out of", len(results))
print("\nWrong predictions:")
print(results[wrong].to_string())

# Share of the 5 neighbors that voted for each species
votes = pd.DataFrame(knn.predict_proba(X_test_scaled),
                     columns=classes, index=X_test.index)
print("\nVotes for the wrong predictions:")
print(votes[wrong].to_string())


# ===== Task 5: Model Evaluation =====
# "macro" takes the plain average of the three classes
print("Accuracy  :", round(accuracy_score(y_test, y_pred), 4))
print("Precision :", round(precision_score(y_test, y_pred,
                                           average="macro"), 4))
print("Recall    :", round(recall_score(y_test, y_pred,
                                        average="macro"), 4))
print("F1-score  :", round(f1_score(y_test, y_pred, average="macro"), 4))

print("\nResults for each class:")
print(classification_report(y_test, y_pred, target_names=classes))

matrix = confusion_matrix(y_test, y_pred)
print("Confusion matrix:")
print(matrix)

fig, ax = plt.subplots(figsize=(5.6, 4.4))
sns.heatmap(matrix, annot=True, cmap="Blues", linewidths=2, square=True,
            xticklabels=classes, yticklabels=classes,
            annot_kws={"size": 14}, cbar_kws={"label": "Number of flowers"})
ax.set(xlabel="Predicted species", ylabel="Actual species",
       title="Confusion Matrix (K = 5)")
fig.tight_layout()
fig.savefig(FIGURES / "fig2_confusion_matrix.png", dpi=200)
plt.close(fig)


# ===== Task 6: Find the Best Value of K =====
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
table = pd.DataFrame({"K": k_values})

# Accuracy on the 30 test flowers
test_accuracy = []
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k).fit(X_train_scaled, y_train)
    test_accuracy.append(model.score(X_test_scaled, y_test))
table["Test accuracy"] = test_accuracy

# Second check: 5-fold cross-validation inside the training data,
# repeated 20 times. The pipeline scales each fold separately.
folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
table["CV accuracy"] = [
    cross_val_score(make_pipeline(StandardScaler(),
                                  KNeighborsClassifier(n_neighbors=k)),
                    X_train, y_train, cv=folds).mean()
    for k in k_values]
print(table.round(4).to_string(index=False))

# Keep the values of K with the highest test accuracy,
# then use the cross-validation accuracy to break the tie
tied = table[table["Test accuracy"] == table["Test accuracy"].max()]
best_k = int(tied.loc[tied["CV accuracy"].idxmax(), "K"])
print("\nHighest test accuracy:", round(table["Test accuracy"].max(), 4))
print("Values of K that reach it:", tied["K"].tolist())
print("Selected value of K:", best_k)

fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.plot(k_values, table["Test accuracy"], color=BLUE, linewidth=2,
        marker="o", markersize=7, label="Test accuracy (30 flowers)")
ax.plot(k_values, table["CV accuracy"], color=ORANGE, linewidth=2,
        linestyle="--", marker="s", markersize=6,
        label="Cross-validation accuracy (training data)")
ax.scatter(best_k, tied["Test accuracy"].max(), s=190, facecolor="none",
           edgecolor="#333333", linewidth=2, zorder=3)
ax.annotate(f"Selected: K = {best_k}", (best_k, tied["Test accuracy"].max()),
            xytext=(0, 14), textcoords="offset points", ha="center")
ax.set(xlabel="Number of neighbors (K)", ylabel="Accuracy",
       title="K vs. Accuracy", xticks=k_values, ylim=(0.90, 1.00))
ax.grid(axis="y", color="#e6e6e6")
ax.legend(frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, -0.15), ncol=2)
fig.tight_layout()
fig.savefig(FIGURES / "fig3_k_vs_accuracy.png", dpi=200)
plt.close(fig)


# ===== Task 7: Predict a New Flower =====
best_model = KNeighborsClassifier(n_neighbors=best_k)
best_model.fit(X_train_scaled, y_train)

new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=features)
new_scaled = scaler.transform(new_flower)     # same scaler as the training data
prediction = best_model.predict(new_scaled)[0]

print("New flower:")
print(new_flower.to_string(index=False))
print("\nPredicted species:", classes[prediction])

distances, positions = best_model.kneighbors(new_scaled)
neighbors = data.loc[X_train.index[positions[0]]]
neighbors.insert(0, "distance", distances[0].round(3))
print(f"\nThe {best_k} nearest training flowers:")
print(neighbors.to_string())
