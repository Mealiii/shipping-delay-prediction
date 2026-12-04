# %% [markdown]
# # Shipping Delay Prediction
#
# Binary classification: predict whether an e-commerce shipment will arrive
# late (`Reached.on.Time_Y.N == 1` means the shipment was **late**).
#
# Workflow:
# 1. Load and inspect the data
# 2. Exploratory data analysis
# 3. Stratified train/test split
# 4. Preprocessing + Random Forest pipeline
# 5. Train vs. test generalisation check
# 6. Decision-threshold selection (out-of-fold, training data only)
# 7. Final evaluation on the held-out test set
# 8. Permutation feature importance

# %% Imports
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# %% Configuration
DATA_PATH = Path("data/Train.csv")
FIGURES_DIR = Path("reports/figures")

TARGET = "Reached.on.Time_Y.N"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Dropped columns:
#   ID                   - row identifier, carries no signal
#   Gender               - no meaningful relationship with the target
#   Customer_rating      - likely recorded after delivery (potential leakage)
#   Customer_care_calls  - likely a consequence of a delay (potential leakage)
# Removing the last two did not change cross-validated ROC-AUC.
DROP_COLS = ["ID", "Gender", "Customer_rating", "Customer_care_calls"]

# When the model flags a shipment as late, it should be right at least this
# often. The decision threshold is tuned to maximise recall under this limit.
MIN_PRECISION = 0.85


def save_figure(name: str) -> None:
    """Save the current matplotlib figure under FIGURES_DIR."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


# %% Load and inspect
df = pd.read_csv(DATA_PATH)

df.info()
print("Duplicate rows:", df.duplicated().sum())
print("Missing values:", df.isna().sum().sum())
print("\nTarget distribution:\n", df[TARGET].value_counts(normalize=True).round(3))

df = df.drop(columns=DROP_COLS)

# %% EDA: numeric features
numeric_cols = df.drop(columns=TARGET).select_dtypes(include="number").columns
categorical_cols = df.select_dtypes(exclude="number").columns

for col in numeric_cols:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df[col], kde=True, ax=axes[0])
    axes[0].set_title(f"Distribution of {col}")
    sns.boxplot(x=df[col], ax=axes[1])
    axes[1].set_title(f"Boxplot of {col}")
    plt.tight_layout()
    plt.show()

# %% EDA: categorical features
for col in categorical_cols:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.countplot(data=df, x=col, order=df[col].value_counts().index, ax=axes[0])
    axes[0].set_title(f"Count of {col}")
    sns.barplot(data=df, x=col, y=TARGET, errorbar=None, ax=axes[1])
    axes[1].set_title(f"Share of late shipments by {col}")
    axes[1].set_ylabel("Late shipment rate")
    plt.tight_layout()
    plt.show()

# %% EDA: correlation with the target
corr = df.select_dtypes(include="number").corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix (numeric features)")
plt.tight_layout()
plt.show()

print("Correlation with target:\n", corr[TARGET].drop(TARGET).sort_values())

# %% Train/test split
X = df.drop(columns=TARGET)
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# %% Model pipeline
categorical_features = X_train.select_dtypes(exclude="number").columns.tolist()
numeric_features = X_train.select_dtypes(include="number").columns.tolist()

# Tree-based models do not need feature scaling, so numeric columns pass through.
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
        ("numeric", "passthrough", numeric_features),
    ],
    remainder="drop",
)

# Depth and leaf size are restricted to limit overfitting.
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

model.fit(X_train, y_train)

# %% Generalisation check (threshold-independent)
# Train scores of a Random Forest are optimistic because the forest is scored
# on samples it was fitted on, so the gap is informative but not a defect.
train_prob = model.predict_proba(X_train)[:, 1]
test_prob = model.predict_proba(X_test)[:, 1]

print(f"ROC-AUC  train: {roc_auc_score(y_train, train_prob):.4f}")
print(f"ROC-AUC  test:  {roc_auc_score(y_test, test_prob):.4f}")

# %% Decision threshold selection
# Probabilities are generated out-of-fold on the training set, so the test set
# plays no part in choosing the threshold.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
oof_prob = cross_val_predict(
    model, X_train, y_train, cv=cv, method="predict_proba"
)[:, 1]

precision, recall, thresholds = precision_recall_curve(y_train, oof_prob)
meets_precision = precision[:-1] >= MIN_PRECISION

if meets_precision.any():
    best_idx = np.argmax(np.where(meets_precision, recall[:-1], -1))
    threshold = thresholds[best_idx]
    print(
        f"Threshold: {threshold:.2f} | out-of-fold recall: {recall[best_idx]:.2f}"
        f" | precision: {precision[best_idx]:.2f}"
    )
else:
    threshold = 0.5
    print(f"No threshold reaches precision >= {MIN_PRECISION}; using 0.5.")

# %% Final evaluation on the test set
y_pred = (test_prob >= threshold).astype(int)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["On time", "Late"]))

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues", ax=ax)
ax.set_title(f"Confusion matrix (threshold = {threshold:.2f})")
save_figure("confusion_matrix")
plt.show()

# %% Permutation feature importance
result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
importance = pd.Series(result.importances_mean, index=X_test.columns).sort_values()

fig, ax = plt.subplots(figsize=(6, 4))
importance.plot.barh(ax=ax)
ax.set_title("Permutation importance (drop in ROC-AUC)")
plt.tight_layout()
save_figure("permutation_importance")
plt.show()
