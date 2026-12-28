# Assignment 2: Multiple Linear Regression using the Advertising Dataset
# Name: Md. Anisur Rahman Zihad    ID: B220305012
# Course: Introduction to Data Science
#
# Keep Advertising.xlsx in the same folder as this file, then run:
#     python B220305012_Assignment_2.py
# Required libraries: pandas, numpy, matplotlib, scikit-learn, openpyxl

from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save the plots as image files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FOLDER = Path(__file__).resolve().parent
FIGURES = FOLDER / "figures"
FIGURES.mkdir(exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True})


# ===== Task 1: Load the Dataset =====
data = pd.read_excel(FOLDER / "Advertising.xlsx")
print("Columns in the file:", list(data.columns))

# The first column is only a serial number (1 to 200), so it is removed.
data = data.drop(columns="Unnamed: 0")

features = ["TV", "Radio", "Newspaper"]
target = "Sales"

print("Number of samples  :", data.shape[0])
print("Number of features :", len(features), "(plus 1 target column)")
print("Feature names      :", features)
print("Target name        :", target)
print("\nData types:")
print(data.dtypes.to_string())


# ===== Task 2: Data Exploration =====
print("First five rows:")
print(data.head())

print("\nDescriptive statistics:")
print(data.describe().round(2))

print("\nMissing values in each column:")
print(data.isnull().sum().to_string())
print("\nDuplicate records:", data.duplicated().sum())

print("\nSkewness of each column:")
print(data.skew().round(2).to_string())

print("\nCorrelation with Sales:")
print(data.corr()[target].drop(target).round(3).to_string())

# Distribution of each variable
fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, column in zip(axes.flat, data.columns):
    ax.hist(data[column], bins=15, color=BLUE, edgecolor="white")
    ax.axvline(data[column].mean(), color=ORANGE, linewidth=2, label="Mean")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Number of records")
    ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / "fig1_distributions.png", dpi=200)
plt.close(fig)

# Relationship between each advertising medium and Sales
fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
for ax, column in zip(axes, features):
    ax.scatter(data[column], data[target], s=28, color=BLUE,
               edgecolor="white", linewidth=0.5)
    slope, start = np.polyfit(data[column], data[target], 1)
    line_x = np.array([data[column].min(), data[column].max()])
    ax.plot(line_x, start + slope * line_x, color=ORANGE, linewidth=2)
    r = data[column].corr(data[target])
    ax.set_title(f"{column} vs Sales (r = {r:.2f})")
    ax.set_xlabel(f"{column} advertising")
axes[0].set_ylabel("Sales")
fig.tight_layout()
fig.savefig(FIGURES / "fig2_media_vs_sales.png", dpi=200)
plt.close(fig)


# ===== Task 3: Data Preprocessing =====
X = data[features]
y = data[target]

# random_state keeps the split the same every time the program runs
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

print("Shape of X:", X.shape, "  Shape of y:", y.shape)
print("Training samples:", len(X_train), f"({len(X_train) / len(X):.0%})")
print("Testing samples :", len(X_test), f"({len(X_test) / len(X):.0%})")


# ===== Task 4: Apply Multiple Linear Regression =====
model = LinearRegression()
model.fit(X_train, y_train)

b0 = model.intercept_
b1, b2, b3 = model.coef_

print(f"Intercept (b0)               : {b0:.4f}")
print(f"Coefficient of TV (b1)       : {b1:.4f}")
print(f"Coefficient of Radio (b2)    : {b2:.4f}")
print(f"Coefficient of Newspaper (b3): {b3:.4f}")
print("\nRegression equation:")
print(f"Sales = {b0:.4f} + {b1:.4f}(TV) + {b2:.4f}(Radio)"
      f" + {b3:.4f}(Newspaper)")


# ===== Task 5: Model Prediction =====
y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual Sales": y_test.to_numpy(),
    "Predicted Sales": y_pred,
    "Prediction Error": y_test.to_numpy() - y_pred,
})
results.index = range(1, len(results) + 1)

print("First 10 predictions (Error = Actual - Predicted):")
print(results.head(10).round(2).to_string())


# ===== Task 6: Model Evaluation =====
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE)      : {mae:.4f}")
print(f"Mean Squared Error (MSE)       : {mse:.4f}")
print(f"Root Mean Squared Error (RMSE) : {rmse:.4f}")
print(f"R2 Score on testing data       : {r2:.4f}")
print(f"R2 Score on training data      : {model.score(X_train, y_train):.4f}")


# ===== Task 7: Visualize Actual vs. Predicted Sales =====
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.scatter(y_test, y_pred, s=48, color=BLUE, edgecolor="white",
           label="Test records")
ax.plot([0, 28], [0, 28], color=ORANGE, linewidth=2, linestyle="--",
        label="Perfect prediction (y = x)")
ax.set(xlim=(0, 28), ylim=(0, 28), aspect="equal",
       xlabel="Actual Sales", ylabel="Predicted Sales",
       title="Actual vs. Predicted Sales")
ax.grid(color="#e6e6e6")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIGURES / "fig3_actual_vs_predicted.png", dpi=200)
plt.close(fig)

error_size = results["Prediction Error"].abs()
print(f"Predictions within 1 unit of actual : {(error_size <= 1).sum()} of 40")
print(f"Predictions within 2 units of actual: {(error_size <= 2).sum()} of 40")

# Show the budgets behind the three largest errors
largest = error_size.nlargest(3).index
worst = results.loc[largest].join(X_test.set_axis(results.index))
print("\nThree largest errors:")
print(worst.round(2).to_string())


# ===== Task 8: Analyze Regression Coefficients =====
coefficients = pd.DataFrame({
    "Feature": features,
    "Regression Coefficient": model.coef_.round(4),
})
print(coefficients.to_string(index=False))

# The three budgets have different ranges, so two more values are compared:
# the correlation with Sales, and the change in predicted Sales when a budget
# rises by one standard deviation (coefficient x standard deviation).
comparison = pd.DataFrame({
    "Feature": features,
    "Correlation": [data[f].corr(data[target]) for f in features],
    "Std. Deviation": X_train.std().to_numpy(),
    "Effect of 1 SD": model.coef_ * X_train.std().to_numpy(),
})
print("\nComparison of the three media:")
print(comparison.round(3).to_string(index=False))


# ===== Task 9: Predict Sales for New Advertising Data =====
new_budget = pd.DataFrame({"TV": [150], "Radio": [25], "Newspaper": [20]})
new_sales = model.predict(new_budget)[0]

print("New advertising budget:")
print(new_budget.to_string(index=False))
print(f"\nPredicted Sales: {new_sales:.2f}")
