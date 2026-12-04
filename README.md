# Shipping Delay Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

A machine learning project that predicts whether an e-commerce shipment will arrive **late**.

The goal is simple: if we know a shipment will probably be late, the company can warn the customer early. When the model says "late", we want it to be right most of the time.

## Results

Evaluated on a test set of 2,200 shipments that the model never saw during training.

| Metric | Value |
| --- | --- |
| ROC-AUC | **0.74** |
| Precision (late shipments) | **0.88** |
| Recall (late shipments) | **0.53** |
| Accuracy | 0.67 |

For comparison, a model that says "late" for every shipment gets 60% accuracy, because 60% of all shipments are late.

<p align="center">
  <img src="reports/figures/confusion_matrix.png" alt="Confusion matrix" width="380">
  <img src="reports/figures/permutation_importance.png" alt="Feature importance" width="440">
</p>

## What we learned

- **Weight and discount are what matter.** `Weight_in_gms` and `Discount_offered` are the only two features with a clear effect. The other features add almost nothing.
- **The model is careful, not complete.** When it says "late", it is right 88% of the time. But it finds only about half of the late shipments (695 out of 1,313).
- **Different models give a similar score.** Random Forest and XGBoost both reached about 0.74 ROC-AUC in early tests. The limit is probably the data, not the model.

## How it works

1. **Clean the data.** No missing values or duplicates were found. Four columns were dropped (see below).
2. **Split the data.** 80% for training, 20% for testing, with the same late/on-time ratio in both parts.
3. **Build a pipeline.** One-hot encoding for text columns, then a Random Forest. The depth of the trees is limited to reduce overfitting.
4. **Choose the decision threshold.** The default threshold of 0.5 is not always the best. We pick the threshold that finds the most late shipments while keeping precision at 85% or higher. This is done only on the training data, using cross-validation, so the test set stays clean.
5. **Test once.** The final model and threshold are evaluated one time on the test set.
6. **Explain the model.** Permutation importance shows which features the model really uses.

### Columns we dropped

| Column | Reason |
| --- | --- |
| `ID` | Only a row number |
| `Gender` | No useful signal |
| `Customer_rating` | Probably given after delivery, so it could leak the answer |
| `Customer_care_calls` | Customers probably call because the shipment is late |

Removing the last two columns did not change the score, so nothing was lost.

## Project structure

```
shipping-delay-prediction/
├── shipping_delay_prediction.py   # full pipeline: EDA, model, threshold, evaluation
├── requirements.txt
├── data/
│   └── README.md                  # where to download the dataset
└── reports/
    └── figures/                   # charts used in this README
```

## How to run

```bash
git clone https://github.com/<your-username>/shipping-delay-prediction.git
cd shipping-delay-prediction
pip install -r requirements.txt
```

Download `Train.csv` (see [data/README.md](data/README.md)) and put it in the `data/` folder. Then run:

```bash
python shipping_delay_prediction.py
```

The script prints the results and saves the charts in `reports/figures/`. It uses `random_state=42`, so you should get the same numbers.

The file is split into sections marked with `# %%`. You can also open it in VS Code or paste each section into a Jupyter or Colab cell.

## Limitations

- The model **misses about 47% of late shipments** (618 out of 1,313 in the test set). This is the price of high precision.
- If missing a late shipment is much more costly than a false alarm, the cheapest choice becomes "flag every shipment as late". In that case this model adds no value.
- The dataset is a public sample. Real company data may behave differently.

## Dataset

[E-Commerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics) on Kaggle: 10,999 shipments and 12 columns. The target `Reached.on.Time_Y.N` is **1 when the shipment was late** and 0 when it arrived on time. Please check the license on the Kaggle page before reusing the data.

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.
