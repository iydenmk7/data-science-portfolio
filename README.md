# Data Science & Machine Learning Projects

A portfolio of two end-to-end Python analytics projects demonstrating exploratory data analysis, statistical modeling, machine learning, data preprocessing, visualization, and results interpretation.

## Featured projects

### 1. NCAA Division I Lacrosse Performance Analytics

**Question:** How strongly is faceoff efficiency associated with a team's overall winning percentage?

Analyzed **72 NCAA Division I men's lacrosse teams** from the 2022–23 season using pandas, NumPy, SciPy, and Matplotlib.

- **Pearson correlation:** `r = 0.531` between faceoff win percentage and team win percentage.
- **OLS regression R²:** `0.281`, describing around 28% of the observed variation in team win percentage.
- Explored statistical significance, correlations, linear regression, residuals, and limitations of observational data.

![Lacrosse faceoff efficiency versus team winning percentage](figures/correlation_plot.svg)

**Explore:** [Lacrosse project methodology and findings](LACROSSE_PROJECT.md) · [Python code](analysis.py) · [Jupyter notebook](analysis.ipynb)

### 2. Bank Term Deposit Prediction

**Question:** Do decision trees outperform logistic regression, and does adding economic indicators improve subscription predictions?

Analyzed **41,188 customer marketing observations** from the UCI Bank Marketing dataset. Trained **four classification models**, with and without five macroeconomic predictors, using scikit-learn pipelines.

- **Best accuracy:** `90.3%` with a depth-limited decision tree and economic indicators.
- **Best F1 score:** `0.365`, compared with `0.332` for logistic regression using the same full feature set.
- Economic features improved F1 for both methods; class imbalance (only 11.3% subscribed) made recall a key limitation.

![Bank classification F1 and recall comparison](projects/bank-term-deposit-prediction/figures/model_comparison.svg)

**Explore:** [Bank project README](projects/bank-term-deposit-prediction/README.md) · [Model training code](projects/bank-term-deposit-prediction/src/train_models.py) · [Model results](projects/bank-term-deposit-prediction/results/model_results.csv)

## Skills demonstrated

| Area | Project experience |
|---|---|
| Python data analysis | pandas, NumPy, data cleaning, exploratory analysis |
| Visualization | Matplotlib, charts communicating quantitative findings |
| Statistics | Pearson and Spearman correlation, ordinary least squares, residual analysis |
| Machine learning | Logistic regression, decision trees, scikit-learn pipelines, one-hot encoding, train/test evaluation |
| Model evaluation | Accuracy, precision, recall, F1, confusion matrices, class imbalance |
| Experimental design | Consistent split, with/without-economic-features comparisons, leakage prevention |

## Running the projects

**Lacrosse analytics:**

```bash
python -m pip install -r requirements.txt
python analysis.py
```

**Bank marketing:**

```bash
cd projects/bank-term-deposit-prediction
python -m pip install -r requirements.txt
# Download bank-additional-full.csv from UCI into data/
python src/train_models.py
```

The lacrosse project includes a compact dataset extract. For the bank project, download the data from the [UCI Bank Marketing repository](https://archive.ics.uci.edu/dataset/222/bank+marketing); it is not redistributed in this repository.

**Note:** Both projects analyze observational data; predictive correlations do not establish causation.
