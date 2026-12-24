"""Analyze the association between NCAA men's lacrosse faceoffs and winning."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "lacrosse_data.csv"
OUTPUT = ROOT / "outputs"
X = "faceoff_win_pct"
Y = "win_loss_pctg"


def load_data(path=DATA):
    """Load the attributed source extract and validate the analytical fields."""
    df = pd.read_csv(path)
    required = ["Team", "total_faceoffs", "faceoff_wins", X, "W", "L", Y]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[required].copy()
    df["Team"] = df["Team"].astype("string").str.strip()
    df[required[1:]] = df[required[1:]].apply(pd.to_numeric, errors="raise")
    if df.isna().any().any() or df["Team"].eq("").any():
        raise ValueError("Missing values or team names")
    if df["Team"].duplicated().any():
        raise ValueError("Duplicate team names")
    if not np.isfinite(df[required[1:]].to_numpy()).all():
        raise ValueError("Non-finite numeric values")
    if not df[[X, Y]].apply(lambda col: col.between(0, 1)).all().all():
        raise ValueError("Percentages must be proportions from 0 to 1")
    if (df[["faceoff_wins", "total_faceoffs", "W", "L"]] < 0).any().any():
        raise ValueError("Negative counts")
    if (df["total_faceoffs"] <= 0).any() or ((df["W"] + df["L"]) <= 0).any():
        raise ValueError("Zero denominator")
    if (df["faceoff_wins"] > df["total_faceoffs"]).any():
        raise ValueError("Faceoff wins exceed attempts")
    # Source percentages are rounded to three decimals. Report discrepancies.
    for name, calculated in [(X, df["faceoff_wins"] / df["total_faceoffs"]),
                             (Y, df["W"] / (df["W"] + df["L"]))]:
        discrepancies = df.loc[(df[name] - calculated).abs() > 0.001, "Team"]
        if len(discrepancies):
            print(f"Source/count discrepancy in {name}: {', '.join(discrepancies)}")
    return df


def analyze(df):
    """Return correlation estimates, regression and team-level residuals."""
    pearson = stats.pearsonr(df[X], df[Y])
    spearman = stats.spearmanr(df[X], df[Y])
    fit = stats.linregress(df[X], df[Y])
    ci = pearson.confidence_interval(confidence_level=0.95)
    summary = pd.Series({
        "teams": len(df),
        "pearson_r": pearson.statistic,
        "pearson_p_nominal": pearson.pvalue,
        "pearson_ci_low_nominal": ci.low,
        "pearson_ci_high_nominal": ci.high,
        "spearman_rho": spearman.statistic,
        "regression_r_squared_in_sample": fit.rvalue ** 2,
        "regression_slope": fit.slope,
        "regression_intercept": fit.intercept,
    }, name="value")
    residuals = df[["Team", X, Y]].copy()
    residuals["fitted_win_pct"] = fit.intercept + fit.slope * df[X]
    residuals["residual"] = df[Y] - residuals["fitted_win_pct"]
    return summary, residuals, fit


def plot_relationship(df, fit, ax=None):
    """Draw observed team rates and the fitted least-squares line."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    x_grid = np.linspace(df[X].min(), df[X].max(), 200)
    ax.scatter(df[X], df[Y], color="#176B87", alpha=0.75,
               s=48, label="NCAA Division I teams")
    ax.plot(x_grid, fit.intercept + fit.slope * x_grid,
            color="#C46836", linewidth=2.4, label="Least-squares fit")
    ax.set(xlabel="Faceoff win percentage", ylabel="Team win percentage",
           title="Faceoff success and team winning percentage",
           xlim=(0.20, 0.70), ylim=(-0.03, 1.0))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.text(0.03, 0.96, f"2022–2023 | n = {len(df)} | r = {fit.rvalue:.3f}",
            transform=ax.transAxes, va="top")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.18)
    ax.legend(loc="lower right", frameon=False)
    return ax


def main():
    df = load_data()
    summary, residuals, fit = analyze(df)
    print(summary.to_string(float_format=lambda v: f"{v:.6g}"))
    print("\nLargest absolute regression residuals:")
    print(residuals.loc[residuals["residual"].abs().nlargest(5).index].to_string(index=False))
    OUTPUT.mkdir(exist_ok=True)
    summary.to_csv(OUTPUT / "summary.csv", header=True)
    residuals.to_csv(OUTPUT / "team_residuals.csv", index=False)
    ax = plot_relationship(df, fit)
    ax.figure.savefig(OUTPUT / "correlation_plot.png", dpi=180)
    ax.figure.savefig(OUTPUT / "correlation_plot.svg")
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
