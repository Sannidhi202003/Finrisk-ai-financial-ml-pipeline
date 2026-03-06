## Overview
An end-to-end financial machine learning system tackling three distinct
problems in a single pipeline: credit default prediction on 5,000 synthetic
loan records, unsupervised anomaly detection on 1,260 simulated trading days,
and portfolio optimization via Monte Carlo efficient frontier mapping across
5 assets. Demonstrates feature engineering, risk scoring, time-series anomaly
flagging, and Sharpe-ratio-maximising weight allocation — all in one codebase.

## Modules

### Module 1 — Credit Risk Scoring
- 5,000 synthetic borrower records across 10 features
- Features: credit score, DTI ratio, delinquencies, income, employment tenure
- 4 classifiers with 5-fold stratified CV and StandardScaler preprocessing
- Best model: Logistic Regression (AUC 97.20%, Accuracy 93.51%)

### Module 2 — Market Anomaly Detection
- 1,260 synthetic trading days (5-year window, 5 correlated assets)
- Injected crash events (COVID-like volatility spikes)
- Isolation Forest (contamination=0.05) vs Z-Score (σ > 2.5) baseline
- 62 anomalous days detected; all injected crash events successfully flagged

### Module 3 — Portfolio Optimization
- 8,000 Monte Carlo random weight allocations across 5 assets
- Efficient frontier mapped with annualized return, volatility, Sharpe ratio
- Optimal vs equal-weight cumulative performance comparison
- Best Sharpe: 0.907 | Return: 24.52% | Volatility: 22.08%

## Model Results — Credit Risk

| Model | AUC | F1 | Accuracy | CV AUC |
|---|---|---|---|---|
| Logistic Regression | 97.20% | 90.87% | 93.51% | 97.29% |
| SVM (RBF) | 96.75% | 89.72% | 92.28% | 95.41% |
| Random Forest | 96.08% | 89.47% | 92.63% | 95.98% |
| Gradient Boosting | 95.72% | 89.34% | 92.98% | 96.24% |
```

---

### Git Commits
```
data(finrisk): generate synthetic 5,000-row loan dataset with 10 borrower features
data(finrisk): simulate 1,260-day multi-asset market returns with injected crash events
feat(finrisk): add credit risk scoring pipeline with 4 classifiers and stratified CV
feat(finrisk): add StandardScaler preprocessing and default probability calibration
feat(finrisk): add Isolation Forest anomaly detection with Z-score baseline comparison
feat(finrisk): add Monte Carlo efficient frontier with 8,000 portfolio simulations
feat(finrisk): add Sharpe-maximising portfolio weight extraction and comparison
viz(finrisk): generate 10 evaluation plots including frontier, anomaly timeline, radar
viz(finrisk): build 6-tab interactive HTML dashboard with embedded charts and lightbox
docs(finrisk): write README with 3-module overview and full results tables
config(finrisk): export results.json with credit, anomaly, and portfolio metrics


Tech Stack 
| Category      | Tool                       | Purpose                                  |
| ------------- | -------------------------- | ---------------------------------------- |
| Language      | Python 3.10+               | All modelling code                       |
| ML Framework  | Scikit-learn 1.3+          | Models, pipelines, cross-validation      |
| Model         | Logistic Regression        | Linear credit risk baseline              |
| Model         | RandomForestClassifier     | Bagging ensemble with feature importance |
| Model         | GradientBoostingClassifier | Boosted credit default model             |
| Model         | SVC (RBF Kernel)           | Margin-based credit classifier           |
| Anomaly       | IsolationForest            | Market anomaly flagging                  |
| Anomaly       | Z-Score (SciPy)            | Statistical baseline comparison          |
| Portfolio     | Monte Carlo Simulation     | 8,000 random weight allocations          |
| Preprocessing | StandardScaler             | Feature normalization                    |
| Data          | Pandas / NumPy             | Synthetic loan and market datasets       |
| Visualization | Matplotlib / Seaborn       | 10 evaluation and insight plots          |
| Statistics    | SciPy                      | Z-score, skewness, correlation           |
| Output        | JSON / CSV                 | Results and model metrics storage        |
