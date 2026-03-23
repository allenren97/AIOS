"""
MMAI 831 — Rx drug MMIX analysis: parametric vs ML models.
Reads MMM_Drug Data.xlsx, fits models, writes figures and metrics to output/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

DesignKind = Literal["log_main", "log_interact", "level_interact"]

# Allow matplotlib cache in workspace when ~/.matplotlib is not writable
_mpl = Path(__file__).resolve().parent / ".mplconfig"
_mpl.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "MMM_Drug Data.xlsx"
OUT = Path(__file__).resolve().parent / "output"
DTCA_COL = "Direct-to-Consumer Advertising (DTCA)"
SALES_COL = "Actual Sales"

TRAIN_YEAR_MAX = 2020
RANDOM_STATE = 42


def mapd(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage deviation; floor denominator for tiny sales."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    nz = y_true[np.abs(y_true) > 1e-12]
    floor = max(np.percentile(np.abs(nz), 5), 1e-6) if len(nz) else 1e-6
    denom = np.maximum(np.abs(y_true), floor)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Volume-weighted MAPE: sum|error| / sum|actual| * 100."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    s = np.sum(np.abs(y_true))
    if s < 1e-12:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / s * 100)


def load_data() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH)
    df = df.rename(
        columns={
            DTCA_COL: "DTCA",
        }
    )
    df["log_sales"] = np.log(df[SALES_COL].clip(lower=1e-6))
    df["log_det"] = np.log(df["Detailing"].clip(lower=1e-6))
    df["log_dtca"] = np.log1p(df["DTCA"].clip(lower=0))
    df["year_c"] = df["Year"] - df["Year"].mean()
    return df


def train_test_mask(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    train = df["Year"] <= TRAIN_YEAR_MAX
    test = df["Year"] > TRAIN_YEAR_MAX
    return train, test


def plot_eda(df: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    for ax, cls in zip(axes[0], df["Class"].unique()):
        sub = df[df["Class"] == cls]
        ax.scatter(sub["Detailing"], sub[SALES_COL], alpha=0.6, s=25, label="Detailing")
        ax.set_title(f"{cls}: Detailing vs Sales")
        ax.set_xlabel("Detailing ($M)")
        ax.set_ylabel("Sales ($B)")

    ax = axes[1, 0]
    for cls in df["Class"].unique():
        sub = df[df["Class"] == cls]
        ax.scatter(sub["DTCA"], sub[SALES_COL], alpha=0.6, s=25, label=cls)
    ax.set_xlabel("DTCA ($M)")
    ax.set_ylabel("Sales ($B)")
    ax.legend(fontsize=8)
    ax.set_title("DTCA vs Sales by class")

    ax = axes[1, 1]
    pivot = df.groupby(["Year", "Class"])[SALES_COL].mean().unstack("Class")
    pivot.plot(ax=ax, marker="o")
    ax.set_title("Mean sales by year and class")
    ax.set_ylabel("Sales ($B)")
    ax.legend(title="Class", fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT / "fig_eda.png", dpi=150)
    plt.close()


def fit_parametric_models(
    df: pd.DataFrame, train: pd.Series
) -> dict[str, sm.regression.linear_model.RegressionResultsWrapper]:
    d = df.loc[train].copy()
    classes = pd.get_dummies(d["Class"], drop_first=True, dtype=float)
    X_base = pd.concat(
        [
            d[["log_det", "log_dtca", "year_c"]].reset_index(drop=True),
            classes.reset_index(drop=True),
        ],
        axis=1,
    )
    y = d["log_sales"].values

    models: dict[str, sm.regression.linear_model.RegressionResultsWrapper] = {}

    # P1: log-log + year + class
    X1 = sm.add_constant(X_base)
    models["P1_log_main"] = sm.OLS(y, X1).fit()

    # P2: add interactions with class (on log spends)
    inter = pd.DataFrame(index=d.index)
    for c in classes.columns:
        inter[f"log_det_x_{c}"] = d["log_det"].values * classes[c].values
        inter[f"log_dtca_x_{c}"] = d["log_dtca"].values * classes[c].values
    X2 = sm.add_constant(pd.concat([X_base, inter], axis=1))
    models["P2_log_interactions"] = sm.OLS(y, X2).fit()

    # P3: levels + interactions (for ROI in $ units on train)
    lev = pd.concat(
        [
            d[["Detailing", "DTCA", "year_c"]].reset_index(drop=True),
            classes.reset_index(drop=True),
        ],
        axis=1,
    )
    inter_lev = pd.DataFrame(index=d.index)
    for c in classes.columns:
        inter_lev[f"det_x_{c}"] = d["Detailing"].values * classes[c].values
        inter_lev[f"dtca_x_{c}"] = d["DTCA"].values * classes[c].values
    X3 = sm.add_constant(pd.concat([lev, inter_lev], axis=1))
    models["P3_level_interactions"] = sm.OLS(d[SALES_COL].values, X3).fit()

    return models


PARAM_KIND: dict[str, DesignKind] = {
    "P1_log_main": "log_main",
    "P2_log_interactions": "log_interact",
    "P3_level_interactions": "level_interact",
}


def build_design_for_parametric(df: pd.DataFrame, kind: DesignKind) -> pd.DataFrame:
    d = df.copy()
    classes = pd.get_dummies(d["Class"], drop_first=True, dtype=float)
    base_log = pd.concat(
        [d[["log_det", "log_dtca", "year_c"]].reset_index(drop=True), classes.reset_index(drop=True)],
        axis=1,
    )
    if kind == "log_main":
        return sm.add_constant(base_log)
    if kind == "log_interact":
        inter = pd.DataFrame()
        for c in classes.columns:
            inter[f"log_det_x_{c}"] = d["log_det"].values * classes[c].values
            inter[f"log_dtca_x_{c}"] = d["log_dtca"].values * classes[c].values
        return sm.add_constant(pd.concat([base_log, inter], axis=1))
    # level_interact
    base_lev = pd.concat(
        [d[["Detailing", "DTCA", "year_c"]].reset_index(drop=True), classes.reset_index(drop=True)],
        axis=1,
    )
    inter_lev = pd.DataFrame()
    for c in classes.columns:
        inter_lev[f"det_x_{c}"] = d["Detailing"].values * classes[c].values
        inter_lev[f"dtca_x_{c}"] = d["DTCA"].values * classes[c].values
    return sm.add_constant(pd.concat([base_lev, inter_lev], axis=1))


def predict_parametric(
    fitted: sm.regression.linear_model.RegressionResultsWrapper,
    df: pd.DataFrame,
    kind: DesignKind,
) -> np.ndarray:
    X = build_design_for_parametric(df, kind).astype(float)
    cols = list(fitted.params.index)
    Xa = X.reindex(columns=cols, fill_value=0.0)
    beta = np.asarray(fitted.params.values, dtype=np.float64)
    Xmat = np.asarray(Xa.values, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.dot(Xmat, beta).ravel()


def fit_ml_models(df: pd.DataFrame, train: pd.Series, test: pd.Series) -> dict:
    feature_cols = ["Detailing", "DTCA", "year_c"]
    cat_cols = ["Class"]

    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), feature_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
        ]
    )

    results = {}
    y_train_log = df.loc[train, "log_sales"].values
    y_test_log = df.loc[test, "log_sales"].values
    y_train_lvl = df.loc[train, SALES_COL].values
    y_test_lvl = df.loc[test, SALES_COL].values

    X_train = df.loc[train, feature_cols + cat_cols]
    X_test = df.loc[test, feature_cols + cat_cols]

    for name, est in [
        ("ML_RF_log", RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE, min_samples_leaf=3)),
        ("ML_GBM_log", GradientBoostingRegressor(random_state=RANDOM_STATE, max_depth=3, n_estimators=300, learning_rate=0.05)),
    ]:
        pipe = Pipeline([("prep", pre), ("model", est)])
        pipe.fit(X_train, y_train_log)
        pred_test_log = pipe.predict(X_test)
        pred_test_sales = np.exp(pred_test_log)
        results[name] = {
            "pipeline": pipe,
            "pred_test_log": pred_test_log,
            "pred_test_sales": pred_test_sales,
            "r2_log": float(r2_score(y_test_log, pred_test_log)),
            "mse_log": float(mean_squared_error(y_test_log, pred_test_log)),
            "r2_lvl": float(r2_score(y_test_lvl, pred_test_sales)),
            "mse_lvl": float(mean_squared_error(y_test_lvl, pred_test_sales)),
            "mapd_lvl": mapd(y_test_lvl, pred_test_sales),
        }

    # Feature importances (GBM)
    gbm = results["ML_GBM_log"]["pipeline"]
    prep: ColumnTransformer = gbm.named_steps["prep"]
    feat_names = prep.get_feature_names_out()
    imp = gbm.named_steps["model"].feature_importances_
    results["feature_importance"] = sorted(
        zip(feat_names, imp), key=lambda x: -x[1]
    )[:15]

    return results


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_data()
    train, test = train_test_mask(df)

    plot_eda(df)

    param_models = fit_parametric_models(df, train)
    best_param_name = min(
        (k for k in param_models if k != "P3_level_interactions"),
        key=lambda k: param_models[k].aic,
    )
    best_fitted = param_models[best_param_name]

    # Parametric predictions on test (best log-sales model by AIC)
    pred_test_log = predict_parametric(best_fitted, df.loc[test], PARAM_KIND[best_param_name])
    y_test_log = df.loc[test, "log_sales"].values
    y_test_sales = df.loc[test, SALES_COL].values
    pred_test_sales = np.exp(pred_test_log)

    p3 = param_models["P3_level_interactions"]
    pred_test_lvl = predict_parametric(p3, df.loc[test], "level_interact")

    metrics_rows = []

    def add_row(model_id: str, split: str, y_true, y_pred, aic=None, bic=None, extra=None):
        row = {
            "model": model_id,
            "split": split,
            "R2": float(r2_score(y_true, y_pred)),
            "MSE": float(mean_squared_error(y_true, y_pred)),
            "MAPD_pct": mapd(y_true, y_pred),
            "wMAPE_pct": wmape(y_true, y_pred),
        }
        if aic is not None:
            row["AIC"] = aic
        if bic is not None:
            row["BIC"] = bic
        if extra:
            row.update(extra)
        metrics_rows.append(row)

    for name, m in param_models.items():
        kind = PARAM_KIND[name]
        if kind == "level_interact":
            y_tr = df.loc[train, SALES_COL].values
            pr = predict_parametric(m, df.loc[train], kind)
            add_row(name, "train", y_tr, pr, aic=float(m.aic), bic=float(m.bic))
        else:
            y_tr = df.loc[train, "log_sales"].values
            pr = predict_parametric(m, df.loc[train], kind)
            add_row(name, "train_log", y_tr, pr, aic=float(m.aic), bic=float(m.bic))

    add_row(best_param_name or "best_param_log", "test_log", y_test_log, pred_test_log)
    add_row(best_param_name or "best_param_log", "test_sales_backtransform", y_test_sales, pred_test_sales)
    add_row("P3_level_interactions", "test_sales", y_test_sales, pred_test_lvl)

    ml = fit_ml_models(df, train, test)
    for key in ("ML_RF_log", "ML_GBM_log"):
        add_row(
            key,
            "test_log",
            y_test_log,
            ml[key]["pred_test_log"],
        )
        add_row(
            key,
            "test_sales_exp",
            y_test_sales,
            ml[key]["pred_test_sales"],
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUT / "metrics.csv", index=False)

    # Partial dependence style: predicted sales vs detailing at means (reference class PPI)
    grid = np.linspace(df["Detailing"].quantile(0.05), df["Detailing"].quantile(0.95), 50)
    ref = df["Class"].mode().iloc[0]
    synth = pd.DataFrame(
        {
            "Detailing": grid,
            "DTCA": np.full_like(grid, df["DTCA"].median(), dtype=float),
            "year_c": np.full_like(grid, 0.0, dtype=float),
            "Class": np.full_like(grid, ref, dtype=object),
        }
    )
    gbm_pipe = ml["ML_GBM_log"]["pipeline"]
    pred_curve = np.exp(gbm_pipe.predict(synth))
    plt.figure(figsize=(7, 4))
    plt.plot(grid, pred_curve, label="GBM (hold DTCA at median, year at mean)")
    plt.xlabel("Detailing ($M)")
    plt.ylabel("Predicted sales ($B)")
    plt.title(f"ML response curve — class fixed at {ref}")
    plt.tight_layout()
    plt.savefig(OUT / "fig_ml_detailing_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(5, 5))
    plt.scatter(y_test_sales, ml["ML_GBM_log"]["pred_test_sales"], alpha=0.65, edgecolors="none")
    mx = max(y_test_sales.max(), ml["ML_GBM_log"]["pred_test_sales"].max())
    plt.plot([0, mx], [0, mx], ls="--", color="gray", lw=1)
    plt.xlabel("Actual sales ($B)")
    plt.ylabel("Predicted sales ($B)")
    plt.title("Test set: GBM vs actual (2021–2024 holdout)")
    plt.tight_layout()
    plt.savefig(OUT / "fig_actual_vs_pred_gbm.png", dpi=150)
    plt.close()

    res = y_test_sales - pred_test_sales
    plt.figure(figsize=(5, 4))
    plt.scatter(pred_test_sales, res, alpha=0.65, edgecolors="none")
    plt.axhline(0, color="gray", ls="--", lw=1)
    plt.xlabel("Predicted sales ($B), parametric log-linear")
    plt.ylabel("Residual ($B)")
    plt.title("Test residuals: best parametric model")
    plt.tight_layout()
    plt.savefig(OUT / "fig_residuals_parametric.png", dpi=150)
    plt.close()

    # Coefficient table for best log-linear model
    coef_tbl = best_fitted.summary2().tables[1]
    coef_tbl.to_csv(OUT / "parametric_coefficients.csv")

    summary = {
        "train_years": f"<= {TRAIN_YEAR_MAX}",
        "test_years": f"> {TRAIN_YEAR_MAX}",
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
        "best_parametric_by_AIC_train": best_param_name,
        "parametric_AIC": {k: float(v.aic) for k, v in param_models.items() if k != "P3_level_interactions"},
        "parametric_BIC": {k: float(v.bic) for k, v in param_models.items() if k != "P3_level_interactions"},
        "test_performance_sales_scale": {
            "param_log_backtransform": {
                "R2": float(r2_score(y_test_sales, pred_test_sales)),
                "MSE": float(mean_squared_error(y_test_sales, pred_test_sales)),
                "MAPD_pct": mapd(y_test_sales, pred_test_sales),
                "wMAPE_pct": wmape(y_test_sales, pred_test_sales),
            },
            "param_P3_levels": {
                "R2": float(r2_score(y_test_sales, pred_test_lvl)),
                "MSE": float(mean_squared_error(y_test_sales, pred_test_lvl)),
                "MAPD_pct": mapd(y_test_sales, pred_test_lvl),
                "wMAPE_pct": wmape(y_test_sales, pred_test_lvl),
            },
            "ML_RF": {
                "R2": ml["ML_RF_log"]["r2_lvl"],
                "MSE": ml["ML_RF_log"]["mse_lvl"],
                "MAPD_pct": ml["ML_RF_log"]["mapd_lvl"],
                "wMAPE_pct": wmape(y_test_sales, ml["ML_RF_log"]["pred_test_sales"]),
            },
            "ML_GBM": {
                "R2": ml["ML_GBM_log"]["r2_lvl"],
                "MSE": ml["ML_GBM_log"]["mse_lvl"],
                "MAPD_pct": ml["ML_GBM_log"]["mapd_lvl"],
                "wMAPE_pct": wmape(y_test_sales, ml["ML_GBM_log"]["pred_test_sales"]),
            },
        },
        "top_gbm_importances": ml["feature_importance"],
    }
    p = best_fitted.params
    def elast_det(cls: str) -> float:
        b = float(p.get("log_det", 0))
        if cls == "SSRI":
            b += float(p.get("log_det_x_SSRI", 0))
        if cls == "Statin":
            b += float(p.get("log_det_x_Statin", 0))
        return b

    def elast_dtca(cls: str) -> float:
        b = float(p.get("log_dtca", 0))
        if cls == "SSRI":
            b += float(p.get("log_dtca_x_SSRI", 0))
        if cls == "Statin":
            b += float(p.get("log_dtca_x_Statin", 0))
        return b

    roi_rows = []
    for cls in sorted(df["Class"].unique()):
        sub = df.loc[train & (df["Class"] == cls)]
        med_s = float(sub[SALES_COL].median())
        med_d = max(float(sub["Detailing"].median()), 1e-6)
        pos_dtca = sub.loc[sub["DTCA"] > 0, "DTCA"]
        scale_a = float(pos_dtca.median()) if len(pos_dtca) else float("nan")
        ed = elast_det(cls)
        ea = elast_dtca(cls)
        # dY (billions) for +$1M spend: dY ≈ ε * Y / X (X in $M as in the dataset)
        row = {
            "class": cls,
            "elasticity_detailing": ed,
            "elasticity_dtca": ea,
            "approx_delta_sales_b_for_plus_1M_detailing": ed * med_s / med_d,
        }
        if not np.isnan(scale_a) and scale_a >= 1e-6:
            row["approx_delta_sales_b_for_plus_1M_dtca"] = ea * med_s / scale_a
            row["dtca_scale_used_median_positive_millions"] = scale_a
        else:
            row["approx_delta_sales_b_for_plus_1M_dtca"] = None
        roi_rows.append(row)
    summary["log_linear_elasticities_by_class"] = roi_rows

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # Elasticities at train means from best log model (PPI baseline; others are relative)
    print("\n=== Assignment summary (see output/) ===\n")
    print(metrics_df.to_string(index=False))
    print("\nBest parametric (lowest AIC on train, log-sales):", best_param_name)
    print(json.dumps(summary["test_performance_sales_scale"], indent=2))


if __name__ == "__main__":
    main()
