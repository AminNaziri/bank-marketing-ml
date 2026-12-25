# Bank Marketing: Term Deposit Subscription Prediction

Predicting which clients of a Portuguese bank will subscribe to a term deposit, so that phone campaigns can contact fewer people while still reaching about 70% of subscribers.

## Results (holdout set, 20% of the data)

| Model | Average Precision (95% CI) | ROC AUC | Precision | Recall |
|---|---|---|---|---|
| **Random Forest** | **0.472** (0.439–0.508) | 0.803 | 0.277 | 0.708 |
| Logistic Regression | 0.446 (0.414–0.480) | 0.795 | 0.262 | 0.696 |
| Decision Tree | 0.435 (0.402–0.471) | 0.783 | 0.290 | 0.658 |
| Dummy baseline | 0.113 | 0.500 | – | – |

Precision and recall are measured at thresholds chosen on the training data (target recall ≥ 0.7).

- Random Forest beats Logistic Regression by 0.026 AP (paired bootstrap, 95% CI 0.013–0.039): significant, but small.
- It selects about 29% of clients and captures about 71% of subscribers (lift ≈ 2.5).

![Precision-Recall curves](images/precision_recall_curve.png)

## Approach

1. **EDA:** class imbalance (11.3% positive), acceptance rates by client attributes, `unknown` values.
2. **Preprocessing:** one-hot encoding, `unknown` kept as a category, `pdays = 999` handled separately.
3. **Leakage control:** `duration` removed; imputation and scaling fitted inside pipelines.
4. **Modeling:** stratified 5-fold CV and grid search, optimising average precision.
5. **Evaluation:** threshold tuning on out-of-fold predictions, holdout test, bootstrap comparison.

## Limitations

- The data is ordered by date but split randomly, so performance on future campaigns may be lower.
- Some design choices were made after seeing earlier cross-validation results.
- Results rely on a single holdout set.

See the end of the notebook for the full list.

## Run it yourself

Tested with Python 3.12.

```bash
git clone https://github.com/aydafateh/bank-marketing-prediction.git
cd bank-marketing-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the data from the [UCI repository](https://archive.ics.uci.edu/dataset/222/bank+marketing), extract `bank-additional-full.csv` (inside `bank-additional.zip`) into the project folder, then:

```bash
jupyter notebook Bank_Marketing.ipynb
```

The grid search takes several minutes.

## Project structure

```
├── Bank_Marketing.ipynb
├── images/
├── requirements.txt
├── LICENSE
└── README.md
```

## Data

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306. Licensed under CC BY 4.0.

## Author

**َAmin Nazirimoghaddam** · [GitHub](https://github.com/aydafateh)

The code is released under the MIT License.
