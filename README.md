# NCAA Division I Lacrosse Performance Analytics

## Research question

How closely is faceoff success associated with overall team winning percentage in men's NCAA Division I lacrosse?

Winning a faceoff can create an offensive possession, but team results also reflect shooting, defense, turnovers, opponent quality and many other factors. This project measures the association rather than assuming that possession translates directly into wins.

## Key findings

| Metric | Result |
|---|---:|
| Teams analyzed | 72 |
| Season | 2022–2023 |
| Pearson correlation (r) | 0.531 |
| Spearman rank correlation | 0.441 |
| Simple linear regression R² (in-sample) | 0.281 |
| Regression slope | 1.502 |
| Pearson p-value (two-sided, nominal) | 1.64 × 10⁻⁶ |
| Pearson 95% confidence interval (nominal, Fisher z) | 0.341–0.679 |

A 10-percentage-point increase in faceoff win rate is associated with approximately 15 percentage points higher fitted team win rate. Faceoff win rate accounts for about 28% of the observed variation in team win rate in the simple linear model. This is an in-sample descriptive result, not a validated prediction of future games.

![Scatterplot of faceoff win percentage versus team win percentage, with fitted regression line](figures/correlation_plot.svg)

## Methodology

1. Obtain season-level team statistics from the SCORE Sports Data Repository.
2. Select team name, faceoff counts, win/loss counts and the two published percentage fields.
3. Validate unique team names, numeric data, nonmissing values, percentage ranges and count consistency.
4. Use pandas for data preparation and exploratory analysis.
5. Use SciPy to calculate Pearson and Spearman correlations, nominal statistical significance, confidence intervals and ordinary least squares regression.
6. Use Matplotlib to visualize the relationship and examine the largest regression residuals.

The analysis uses published rounded percentages, rather than recomputing them from counts, to reproduce the original result.

## Reproduce the analysis

Requires Python 3.10+.

```bash
git clone https://github.com/iydenmk7/ncaa-lacrosse-performance-analytics.git
cd ncaa-lacrosse-performance-analytics
python -m pip install -r requirements.txt
python analysis.py
```

The script prints the statistical summary and saves a scatterplot and team-level regression residuals in `outputs/`. Open `analysis.ipynb` for an interactive walkthrough.

## Data source

Jack Fay, A.J. Dykstra and Ivan Ramler, *Team statistics for NCAA Division 1 Men's and Women's Lacrosse*, SCORE Sports Data Repository, July 24, 2023.

- [Dataset documentation](https://data.scorenetwork.org/lacrosse/lacrosse_ncaa_div1.html)
- [Original CSV at a fixed Git revision](https://github.com/SCOREnetworkorg/sports-data-repository/blob/15c12ca4412cf596b590320640ae903c2a5641c2/data/lacrosse_men_ncaa_div1_2022_2023.csv)

The included CSV is a seven-column extract of the original dataset for this specific analysis; it is not the full source dataset. The underlying statistics are credited to the original contributors and NCAA. No new license is asserted over the source data.

## Limitations and next steps

- One season, aggregated by team; the data do not establish causal effects or game-level prediction accuracy.
- Team results are interdependent because teams play each other. The nominal p-value and confidence interval assume independent observations and should be treated as exploratory rather than definitive inference.
- The regression does not control for strength of schedule, shooting efficiency, defensive performance, or other potential confounders.
- A future extension could compare multiple seasons, evaluate additional predictors and use held-out seasons for model validation.

## Repository structure

| File | Purpose |
|---|---|
| `analysis.py` | Reproducible statistical analysis and plot generation |
| `analysis.ipynb` | Interactive notebook |
| `data/lacrosse_data.csv` | Analysis-ready extract of 72 team records |
| `figures/correlation_plot.svg` | Portfolio visualization |
| `requirements.txt` | Python dependencies |

**Tools:** Python, pandas, NumPy, SciPy, Matplotlib, Jupyter Notebook.
