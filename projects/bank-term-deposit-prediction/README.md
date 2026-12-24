# Predicting Bank Term Deposit Subscriptions

**Python · pandas · scikit-learn · Matplotlib**

Analyzed **41,188 bank marketing observations** from the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing). Compared logistic regression and decision trees with and without five macroeconomic indicators to predict whether customers subscribe to a term deposit.

## Research questions
1. Does the decision tree outperform logistic regression?
2. Do economic indicators improve predictive performance?

## Methodology
- **Base:** 14 customer and campaign-history predictors.
- **Full:** the same 14 predictors plus five economic indicators (employment variation, CPI, consumer confidence, Euribor, number of employees).
- Excluded `duration` because it is unknown before completing the call.
- One-hot encoded categorical features and standardized numeric features in scikit-learn pipelines.
- Stratified 80/20 train/test split (32,950 train; 8,238 test; `random_state=42`).
- Logistic regression (`max_iter=2000`) and decision trees (`max_depth=5`) evaluated by accuracy, precision, recall, F1, and confusion matrices.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic (Base) | 0.898 | 0.682 | 0.180 | 0.285 |
| Logistic (Full) | 0.901 | **0.690** | 0.219 | 0.332 |
| Tree (Base) | 0.899 | 0.645 | 0.225 | 0.334 |
| **Tree (Full)** | **0.903** | 0.685 | **0.249** | **0.365** |

![F1 and Recall comparison](figures/model_comparison.svg)

The decision tree including economic indicators delivered the strongest F1 score (0.365) and 90.3% accuracy. Economic indicators improved F1 for both model families. Only 11.3% of customers subscribed, so high accuracy concealed weak detection of subscribers: the best model correctly identified **231 of 928** actual subscribers (24.9% recall).

![Subscription distribution](figures/subscription_distribution.svg)

These findings show predictive association, not causation. The held-out random split is not a test of forecasting future campaigns.

## Reproduce
Requires Python 3.10+:

```bash
python -m pip install -r requirements.txt
```

Download `bank-additional-full.csv` from [UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing) and save it as `data/bank-additional-full.csv`. Then:

```bash
python src/train_models.py
```

The script saves CSV model metrics and confusion matrices in `results/` and PNG charts in `figures/`.

## Files
- `src/train_models.py`: reproducible preprocessing, training, and evaluation
- `results/`: test-set metrics and confusion matrices
- `figures/`: summary charts
- `data/README.md`: dataset download instructions
- `requirements.txt`: project dependencies

## Attribution
Moro, Cortez & Rita (2014), *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, *Decision Support Systems*. Dataset hosted by UCI; source data is not redistributed here.
