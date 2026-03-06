# 💹 FinRisk AI — Financial Risk Scoring & Market Intelligence

> A unique, end-to-end financial ML system combining **Credit Risk Scoring**, **Market Anomaly Detection**, and **Portfolio Optimization** in a single pipeline with an interactive dashboard.

---

## 🏗️ Project Architecture

```
finrisk/
├── models/
│   └── pipeline.py          ← Full 3-module ML pipeline (~500 lines)
├── charts/                  ← 10 generated PNG charts
│   ├── 01_credit_model_comparison.png
│   ├── 02_roc_pr_curves.png
│   ├── 03_feature_importance.png
│   ├── 04_risk_score_distribution.png
│   ├── 05_confusion_matrices.png
│   ├── 06_market_anomaly_detection.png
│   ├── 07_returns_correlation.png
│   ├── 08_efficient_frontier.png
│   ├── 09_cumulative_returns.png
│   └── 10_composite_dashboard.png
├── dashboard.html           ← Interactive 6-tab dashboard
├── results.json             ← All metrics & insights
└── README.md
```

---

## 🚀 Quick Start

```bash
# Install
pip install scikit-learn pandas numpy matplotlib seaborn scipy

# Run full pipeline (trains all models, generates all charts)
python models/pipeline.py

# Open dashboard in browser
open dashboard.html
```

---

## 🔬 The Three Modules

### Module 1 — Credit Risk Scoring
Predicts **loan default probability** on 5,000 synthetic borrower records.

**Features engineered:**
- Age, Income, Loan Amount, Loan Term
- Credit Score, Debt-to-Income Ratio
- Number of Accounts, Delinquencies
- Employment Years, Loan Purpose

**Models trained with 5-fold stratified CV:**

| Model | AUC | F1 | Accuracy | CV AUC |
|---|---|---|---|---|
| **Logistic Regression** | **97.20%** | 90.87% | 93.51% | **97.29%** |
| SVM (RBF) | 96.75% | 89.72% | 92.28% | 95.41% |
| Random Forest | 96.08% | 89.47% | 92.63% | 95.98% |
| Gradient Boosting | 95.72% | 89.34% | 92.98% | 96.24% |

### Module 2 — Market Anomaly Detection
Detects **abnormal trading days** in 5 years of simulated multi-asset returns.

- **Isolation Forest** (primary): 5% contamination → 62 anomalies flagged
- **Z-Score baseline** (secondary): σ > 2.5 → 14 extreme days
- **Features used**: mean return, volatility, range, rolling correlation, skewness
- Injected crash events (COVID-like) successfully recovered by Isolation Forest

### Module 3 — Portfolio Optimization (Efficient Frontier)
Finds the **optimal asset allocation** via Monte Carlo simulation.

- 8,000 random portfolio weight combinations
- 5 synthetic assets (ALPHA, BETA, GAMMA, DELTA, OMEGA)
- **Best Sharpe Ratio: 0.907**
- **Optimal Portfolio**: 24.52% annualized return at 22.08% volatility
- Compares optimal vs equal-weight strategies over 5 years

---

## 📊 Charts

| # | Chart | Module |
|---|---|---|
| 01 | Model Comparison (AUC / F1 / Avg Precision) | Credit Risk |
| 02 | ROC Curves + Precision-Recall Curves | Credit Risk |
| 03 | Feature Importances (Random Forest) | Credit Risk |
| 04 | Risk Score Distribution + Credit Score vs Risk | Credit Risk |
| 05 | Confusion Matrices — all 4 models | Credit Risk |
| 06 | Anomaly Detection: returns, volatility, scores | Anomaly |
| 07 | Monthly Returns Heatmap + Correlation Matrix | Portfolio |
| 08 | Efficient Frontier + Optimal Weights Pie | Portfolio |
| 09 | Cumulative Returns: assets + optimal vs equal-weight | Portfolio |
| 10 | Composite: PCA, Radar, DTI Dist., Scatter, Sharpe | All |

---

## 📈 Key Insights

1. **Logistic Regression dominates** — after StandardScaler, the credit features become nearly linearly separable, making LR the top performer despite its simplicity.
2. **Credit score is the most predictive feature**, followed by debt-to-income ratio and delinquency history — consistent with real-world lending.
3. **Isolation Forest successfully flagged injected crash events** — the 5 injected crash days all fell within the 62 flagged anomalies.
4. **The efficient frontier confirms diversification benefits** — equal-weight portfolios consistently underperform optimized allocations on a risk-adjusted basis.
5. **Rolling Sharpe ratio** drops sharply during the injected crash events, demonstrating direct linkage between anomaly detection and portfolio risk.

---

## 🛠️ Tech Stack

| Library | Use |
|---|---|
| scikit-learn | ML models, metrics, preprocessing |
| pandas | Data wrangling, time series |
| numpy | Numerical computation |
| matplotlib | All charts |
| seaborn | Heatmaps, statistical plots |
| scipy | Z-score anomaly baseline |

---

## 📄 License

MIT — free to use, adapt, and distribute.
