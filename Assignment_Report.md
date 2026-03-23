# MMAI 831 — AI on-the-Spot: Rx Drug MMIX Analysis  
**Comparing parametric and machine learning models for sales prediction and inference**

**Team members:** [Add all names here]

---

## 1. Introduction

This report compares a **parametric** specification to a **machine learning (ML)** approach for explaining and predicting **U.S. prescription drug sales** (`Actual Sales`, $ billions) using **Detailing** ($ millions) and **Direct-to-Consumer Advertising / DTCA** ($ millions), with **therapeutic class** (PPI, SSRI, Statin) and **time** as context. The parametric family emphasizes **interpretable elasticities and interactions**; the ML family emphasizes **nonlinear fit** and **flexible response shapes** without a closed-form story.

We benchmark **two OLS models on log sales** (main effects only vs. main effects plus **class × log-spend** interactions), one **level OLS with interactions** (for dollar-denominated marginal effects), and two tree ensembles trained on **log sales**: **Random Forest** and **Gradient Boosting**. All results below are reproducible with `analysis.py` in this folder.

---

## 2. Data and exploratory patterns

The file `MMM_Drug Data.xlsx` contains **207** brand–year observations (2013–2024), **22** molecules, and **3** classes. Detailing and DTCA vary widely; many observations have **zero or very small DTCA**, so exploratory plots (see `output/fig_eda.png`) show **heterogeneous** relationships between spend and sales by class and year.

**Design choice (assignment-aligned):** we use a **temporal train/test split**: **train on 2013–2020** (n = 119) and **test on 2021–2024** (n = 88). This mimics **forecasting the recent period** from history rather than a random row split, which would leak future-year information into training for the same brand.

---

## 3. Parametric models

### 3.1 Specification

- **P1 — Log main effects:**  
  \(\log(\text{Sales}) \sim \log(\text{Det}) + \log(1+\text{DTCA}) + \text{year (centered)} + \text{class dummies}\).

- **P2 — Log with interactions (selected within family by AIC):**  
  Same as P1 plus **class × \(\log\)Det** and **class × \(\log(1+\text{DTCA})\)** terms.  
  **PPI** is the omitted class category.

- **P3 — Levels with interactions:**  
  \(\text{Sales} \sim \text{Det} + \text{DTCA} + \text{year}_c + \text{class} + \text{class}×\text{Det} + \text{class}×\text{DTCA}\) for **marginal dollars-on-dollars** intuition on the training sample.

### 3.2 Model choice inside the parametric family

| Model | AIC (train, log sales) | BIC (train, log sales) |
|--------|-------------------------|-------------------------|
| P1 main effects | 404.96 | **421.63** |
| **P2 + interactions** | **401.27** | 429.06 |

**AIC favors P2** (better fit after penalizing complexity); **BIC favors P1** (simpler model). We **retain P2 as the primary parametric model** because the assignment stresses **context-dependent effects** of Detailing and DTCA, and P2 formalizes that through **interactions**. Coefficients are saved in `output/parametric_coefficients.csv`.

**Substantive takeaways from P2 (train):**

- **DTCA** has a **positive main effect** on \(\log\) sales for the PPI baseline; the **SSRI × DTCA** interaction is not significant at conventional levels, while **Statin** shows a **positive incremental DTCA slope** (coefficient positive; see table in appendix CSV).
- **Detailing** shows a **strong positive incremental effect for SSRI** (large, significant **logDet × SSRI** term), offsetting a **small, insignificant** baseline \(\log\)Det coefficient. **Statins** show a **positive but less precise** incremental detailing slope.

These patterns support the idea that **“detailing works” is not universal**—it depends on **therapeutic class**, consistent with different physician and patient decision processes across categories.

---

## 4. Machine learning models

We fit **Random Forest** and **Gradient Boosting** regressors on **log sales**, using **standardized** Detailing, DTCA, centered year, and **one-hot class** (PPI omitted). Hyperparameters are moderate (tree depth capped, minimum leaf size for RF) to limit overfitting given **n = 119** training rows.

**Variable importance (GBM, train):** Detailing dominates (~76%), DTCA is second (~16%), year and class dummies contribute the remainder (`output/summary.json`). This aligns with EDA: **spend levels** drive most predictable variation, while **class and time** modulate the response.

A **single-variable response curve** for the GBM (Detailing grid, DTCA at median, year at mean, class fixed) is in `output/fig_ml_detailing_curve.png`.

---

## 5. Out-of-sample performance (2021–2024, $ billions)

Predictions are compared on **actual sales in billions** (parametric log model: \(\exp\) of predicted \(\log\) sales).

| Approach | Test \(R^2\) | Test MSE | wMAPE (%) |
|-----------|--------------|----------|-----------|
| **Parametric P2** (log, back-transformed) | 0.52 | 97.98 | **55.5** |
| Parametric P3 (levels) | 0.30 | 143.41 | 65.2 |
| ML Random Forest | 0.54 | 94.02 | 55.0 |
| **ML Gradient Boosting** | **0.61** | **80.30** | **48.8** |

We also report **MAPD** in `output/metrics.csv`; with **very small sales** for some brands, raw percentage errors can be volatile, so **wMAPE** (volume-weighted) is emphasized here as a **stable error scale** for management.

**Diagnostic figures:** `output/fig_actual_vs_pred_gbm.png` (GBM vs actual) and `output/fig_residuals_parametric.png` (parametric residuals on test).

---

## 6. Trade-offs and choice of “final insights” model

| Criterion | Best parametric (P2) | Best ML (GBM) |
|-----------|----------------------|----------------|
| **Predictive accuracy** on 2021–2024 | Moderate | **Stronger** (higher \(R^2\), lower MSE, lower wMAPE) |
| **Interpretability** | **High** — elasticities, tests, interactions | Lower — implicit interactions, harder to explain to non-technical stakeholders |
| **Estimation / diagnostics** | Classical inference, residual checks | Cross-validated tuning would be ideal; here we used transparent defaults |
| **Actionable “why”** | **Clear story by class** | **Clear “how much lift”** from curves and importances |

**Decision:** We select the **parametric P2 (log-linear with class interactions)** as the **primary model for managerial insights** (elasticities, heterogeneity by class, statistical evidence). We **retain the GBM as a secondary forecasting layer** when the team’s priority is **pure prediction** (e.g., short-term brand-level forecasts) rather than **coefficient-based storytelling**.

This split follows the assignment: use ML to **benchmark** realism of the linearized story, then choose **one** lens for **ROI/elasticity** interpretation.

---

## 7. Elasticities, approximate ROI, and heterogeneity

From **P2**, **class-specific elasticities** (detailing and DTCA) are computed as baseline \(\log\)-spend coefficients plus applicable interaction terms. Using **training-sample medians** for scale (and **median positive DTCA** as a typical intensity when many zeros exist), **approximate** incremental **sales ($B)** from **+\$1M** in each lever is:

| Class | Elasticity Det | Elasticity DTCA | ≈ ΔSales ($B) per +\$1M Det | ≈ ΔSales ($B) per +\$1M DTCA* |
|-------|----------------|-----------------|-----------------------------|--------------------------------|
| PPI | −0.13 (baseline not significant) | 0.29 | −0.026 | 0.060 |
| SSRI | **0.74** | 0.12 | **0.167** | 0.051 |
| Statin | 0.41 | 0.43 | 0.078 | 0.076 |

\*DTCA increment evaluated at **median positive DTCA** scale for that class on the training window (see `output/summary.json`).

**Interpretation:** For **SSRIs**, **detailing** shows the **largest implied elasticity** among classes, suggesting **rep-driven education** may be especially consequential where clinical differentiation and switching matter. **Statins** combine **meaningful DTCA elasticity** with moderate detailing elasticity—consistent with **mass-market, guideline-driven** demand where consumer awareness and payer dynamics matter. **PPI** baseline coefficients are **noisy** (wide confidence intervals on baseline \(\log\)Det); decisions there should **lean on scenario simulation** rather than point elasticity alone.

---

## 8. Actionable recommendations

1. **Allocate detailing intensity by class, not with a single national rule.** The estimated **SSRI–detailing interaction** supports **higher rep investment** where physician detailing appears to move \(\log\) sales most, subject to compliance and portfolio constraints.  
2. **Treat DTCA as a complement especially for Statins (and, to a lesser extent, baseline PPI patterns)**—DTCA elasticities are **positive** in the log specification; use **GBM response surfaces** to sanity-check **saturation** before large budget shifts.  
3. **Use the temporal holdout** (2021–2024) as an **ongoing backtesting habit**: re-estimate P2 quarterly, keep GBM as a **challenger model**, and **monitor wMAPE** by class.  
4. **Invest in data with richer controls** (e.g., competitive detailing, formulary status) if available; with only Detailing, DTCA, class, and year, both families **leave substantial variance unexplained** (test \(R^2\) ≈ 0.52–0.61).

---

## References

Course materials (MMAI 831, AI on-the-Spot). No external sources required for the core models; implementation uses **statsmodels** and **scikit-learn** (cite in appendix if your citation style requires software).

---

## Appendix (does not count toward page limit)

- **Code:** `analysis.py`  
- **Dependencies:** `requirements.txt`; run `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python analysis.py`  
- **Tables:** `output/metrics.csv`, `output/parametric_coefficients.csv`, `output/summary.json`  
- **Figures:** `output/fig_eda.png`, `output/fig_ml_detailing_curve.png`, `output/fig_actual_vs_pred_gbm.png`, `output/fig_residuals_parametric.png`
