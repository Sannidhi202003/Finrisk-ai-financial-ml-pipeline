"""
================================================================
  FinRisk AI — Financial Risk Scoring & Market Anomaly Detection
================================================================
Three modules in one pipeline:

  MODULE 1 — Credit Risk Scoring
    Synthetic loan dataset → predict default probability
    Models: Logistic Regression, Random Forest, XGBoost-style GBM, SVM

  MODULE 2 — Market Anomaly Detection
    Synthetic daily returns → flag anomalous trading days
    Models: Isolation Forest, Local Outlier Factor, Z-Score baseline

  MODULE 3 — Portfolio Optimization Insights
    Synthetic multi-asset returns → efficient frontier, Sharpe ratios,
    correlation heatmap, rolling volatility

Charts saved: charts/*.png
Results saved: results.json
"""

import os, warnings, json
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    IsolationForest
)
from sklearn.svm import SVC
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA

# ── Theme ─────────────────────────────────────────────
BG    = "#050810"
SURF  = "#090D1A"
CARD  = "#0D1220"
BORD  = "#1A2035"
GOLD  = "#F5C542"
GREEN = "#00E5A0"
RED   = "#FF4D6D"
BLUE  = "#3B9EFF"
PURP  = "#9B6DFF"
CYAN  = "#00D4FF"
MUTED = "#4A5578"
TEXT  = "#D8E0F5"
PAL   = [BLUE, GREEN, GOLD, RED, PURP, CYAN, "#FF8C42", "#FF6B9D"]

CHART_DIR = os.path.join(os.path.dirname(__file__), "..", "charts")
os.makedirs(CHART_DIR, exist_ok=True)

def theme():
    plt.rcParams.update({
        "figure.facecolor": BG,  "axes.facecolor": CARD,
        "axes.edgecolor": BORD,  "axes.labelcolor": TEXT,
        "xtick.color": TEXT,     "ytick.color": TEXT,
        "text.color": TEXT,      "grid.color": BORD,
        "grid.linestyle": "--",  "grid.alpha": 0.6,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 13,    "axes.labelsize": 11,
        "figure.dpi": 100,
    })

theme()
rng = np.random.default_rng(42)

print("=" * 60)
print("  FinRisk AI — Financial ML Pipeline")
print("=" * 60)

# ══════════════════════════════════════════════════════════════
#  MODULE 1: CREDIT RISK SCORING
# ══════════════════════════════════════════════════════════════
print("\n📦 MODULE 1: Credit Risk Scoring")
N = 5000

# Synthetic loan dataset
age            = rng.integers(22, 70, N)
income         = rng.normal(55000, 25000, N).clip(15000, 250000)
loan_amount    = rng.normal(15000, 10000, N).clip(1000, 80000)
loan_term      = rng.choice([12, 24, 36, 48, 60, 72], N)
credit_score   = rng.integers(300, 850, N)
debt_to_income = rng.beta(2, 5, N) * 0.8
num_accounts   = rng.integers(1, 20, N)
delinquencies  = rng.choice([0,0,0,0,0,1,1,2,3], N)
employment_yrs = rng.gamma(3, 2, N).clip(0, 30)
loan_purpose   = rng.choice(["home","car","education","personal","business"], N)

# Default probability (realistic formula)
default_prob = (
    0.3 * (1 - (credit_score - 300) / 550)
    + 0.2 * debt_to_income
    + 0.15 * (delinquencies / 3).clip(0, 1)
    + 0.1 * (loan_amount / income).clip(0, 1)
    - 0.1 * (employment_yrs / 30)
    - 0.05 * (income / 250000)
    + rng.normal(0, 0.05, N)
).clip(0, 1)
default = (default_prob > 0.45).astype(int)

le = LabelEncoder()
loan_purpose_enc = le.fit_transform(loan_purpose)

df_credit = pd.DataFrame({
    "age": age, "income": income, "loan_amount": loan_amount,
    "loan_term": loan_term, "credit_score": credit_score,
    "debt_to_income": debt_to_income, "num_accounts": num_accounts,
    "delinquencies": delinquencies, "employment_yrs": employment_yrs,
    "loan_purpose": loan_purpose_enc, "default": default
})
df_credit["default_prob"] = default_prob

X_cr = df_credit.drop(["default", "default_prob"], axis=1).values
y_cr = df_credit["default"].values
feat_names = list(df_credit.drop(["default","default_prob"], axis=1).columns)

X_tr, X_te, y_tr, y_te = train_test_split(X_cr, y_cr, test_size=0.2,
                                            random_state=42, stratify=y_cr)
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

credit_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=0.5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                       max_depth=4, random_state=42),
    "SVM (RBF)":           SVC(kernel="rbf", probability=True, C=1.5, random_state=42),
}

credit_results = {}
for name, clf in credit_models.items():
    clf.fit(X_tr_s, y_tr)
    y_pred = clf.predict(X_te_s)
    y_prob = clf.predict_proba(X_te_s)[:, 1]
    cv = cross_val_score(clf, X_tr_s, y_tr, cv=StratifiedKFold(5), scoring="roc_auc")
    credit_results[name] = {
        "accuracy": round(accuracy_score(y_te, y_pred)*100, 2),
        "f1":       round(f1_score(y_te, y_pred)*100, 2),
        "roc_auc":  round(roc_auc_score(y_te, y_prob)*100, 2),
        "avg_prec": round(average_precision_score(y_te, y_prob)*100, 2),
        "cv_auc":   round(cv.mean()*100, 2),
        "y_pred": y_pred, "y_prob": y_prob,
    }
    print(f"  ✓ {name:25s}  AUC={credit_results[name]['roc_auc']}%  CV={credit_results[name]['cv_auc']}%")

# ══════════════════════════════════════════════════════════════
#  MODULE 2: MARKET ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════
print("\n📦 MODULE 2: Market Anomaly Detection")
DAYS = 1260  # 5 years of trading days
dates = pd.date_range("2019-01-01", periods=DAYS, freq="B")

# Simulate 5 assets with correlated returns
cov = np.array([
    [1.0, 0.7, 0.5, 0.3, 0.2],
    [0.7, 1.0, 0.6, 0.4, 0.1],
    [0.5, 0.6, 1.0, 0.5, 0.3],
    [0.3, 0.4, 0.5, 1.0, 0.4],
    [0.2, 0.1, 0.3, 0.4, 1.0],
]) * 0.0002
means = np.array([0.0004, 0.0003, 0.0005, 0.0002, 0.0006])
returns = rng.multivariate_normal(means, cov, DAYS)

# Inject crash events (COVID-like, mini-crashes)
crash_days = [250, 251, 252, 253, 500, 750, 900]
for d in crash_days:
    returns[d] -= rng.uniform(0.03, 0.06, 5)

assets = ["ALPHA", "BETA", "GAMMA", "DELTA", "OMEGA"]
df_ret = pd.DataFrame(returns, columns=assets, index=dates)

# Market features for anomaly detection
market_feats = pd.DataFrame({
    "mean_return":   df_ret.mean(axis=1),
    "volatility":    df_ret.std(axis=1),
    "range":         df_ret.max(axis=1) - df_ret.min(axis=1),
    "corr_alpha_beta": df_ret["ALPHA"].rolling(5).corr(df_ret["BETA"]),
    "rolling_vol":   df_ret.mean(axis=1).rolling(20).std(),
    "skewness":      df_ret.apply(lambda r: stats.skew(r), axis=1),
}).dropna()

X_mkt = StandardScaler().fit_transform(market_feats.values)

# Isolation Forest
iso = IsolationForest(contamination=0.05, n_estimators=200, random_state=42)
iso_labels = iso.fit_predict(X_mkt)  # -1 = anomaly
iso_scores = iso.score_samples(X_mkt)

# Z-Score baseline
z_scores = np.abs(stats.zscore(market_feats["mean_return"].values))
z_anomaly = (z_scores > 2.5).astype(int)

n_anomalies = (iso_labels == -1).sum()
print(f"  ✓ Isolation Forest: {n_anomalies} anomalies detected ({n_anomalies/len(iso_labels)*100:.1f}%)")
print(f"  ✓ Z-Score baseline: {z_anomaly.sum()} anomalies flagged")

# ══════════════════════════════════════════════════════════════
#  MODULE 3: PORTFOLIO OPTIMIZATION
# ══════════════════════════════════════════════════════════════
print("\n📦 MODULE 3: Portfolio Optimization")
n_portfolios = 8000
port_returns, port_vols, port_sharpes, port_weights = [], [], [], []

rf_rate = 0.045 / 252  # daily risk-free
ann = 252

for _ in range(n_portfolios):
    w = rng.dirichlet(np.ones(5))
    p_ret = (df_ret * w).sum(axis=1)
    ann_ret = p_ret.mean() * ann
    ann_vol = p_ret.std() * np.sqrt(ann)
    sharpe = (ann_ret - rf_rate * ann) / ann_vol
    port_returns.append(ann_ret)
    port_vols.append(ann_vol)
    port_sharpes.append(sharpe)
    port_weights.append(w)

port_df = pd.DataFrame({
    "return": port_returns, "volatility": port_vols,
    "sharpe": port_sharpes
})
best_idx = port_df["sharpe"].idxmax()
best_w   = port_weights[best_idx]
print(f"  ✓ Best Sharpe Ratio: {port_df['sharpe'].max():.3f}")
print(f"  ✓ Best Portfolio Return: {port_df.loc[best_idx,'return']*100:.2f}%  Vol: {port_df.loc[best_idx,'volatility']*100:.2f}%")

# ══════════════════════════════════════════════════════════════
#  CHARTS
# ══════════════════════════════════════════════════════════════
print("\n📊 Generating charts...")

# ── CHART 1: Credit Risk Model Comparison ─────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(BG)
fig.suptitle("Credit Risk Model Performance", fontsize=16,
             color=TEXT, fontweight="bold", y=1.02)

names_abbr = ["LR", "RF", "GBM", "SVM"]
metrics_list = [
    ("roc_auc", "ROC-AUC (%)", BLUE),
    ("f1",      "F1 Score (%)", GREEN),
    ("avg_prec","Avg Precision (%)", GOLD),
]
for ax, (metric, label, color) in zip(axes, metrics_list):
    vals = [credit_results[n][metric] for n in credit_models]
    bars = ax.bar(names_abbr, vals, color=color, alpha=0.85,
                  edgecolor=BG, width=0.55)
    ax.set_ylabel(label); ax.set_ylim(50, 102)
    ax.grid(axis="y")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.3, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold", color=TEXT)
    ax.set_facecolor(CARD)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/01_credit_model_comparison.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 1")

# ── CHART 2: ROC Curves (Credit Risk) ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor(BG)

ax = axes[0]; ax.set_facecolor(CARD)
ax.plot([0,1],[0,1],"--", color=MUTED, lw=1.5)
for (name, res), col in zip(credit_results.items(), PAL):
    fpr, tpr, _ = roc_curve(y_te, res["y_prob"])
    ax.plot(fpr, tpr, color=col, lw=2.5,
            label=f"{name} ({res['roc_auc']:.1f}%)")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — Credit Default", fontweight="bold")
ax.legend(fontsize=9, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.grid(True)

ax = axes[1]; ax.set_facecolor(CARD)
for (name, res), col in zip(credit_results.items(), PAL):
    pr, rec, _ = precision_recall_curve(y_te, res["y_prob"])
    ax.plot(rec, pr, color=col, lw=2.5, label=f"{name}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves — Credit Default", fontweight="bold")
ax.legend(fontsize=9, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.grid(True)

plt.tight_layout()
plt.savefig(f"{CHART_DIR}/02_roc_pr_curves.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 2")

# ── CHART 3: Feature Importance (RF) ──────────────────────────
rf_clf = credit_models["Random Forest"]
imp = pd.Series(rf_clf.feature_importances_, index=feat_names).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(11, 7))
fig.patch.set_facecolor(BG); ax.set_facecolor(CARD)
colors = [PAL[i % len(PAL)] for i in range(len(imp))]
bars = ax.barh(imp.index, imp.values, color=colors, height=0.6, edgecolor=BG)
ax.set_xlabel("Importance Score")
ax.set_title("Feature Importances — Credit Risk (Random Forest)",
             fontsize=14, fontweight="bold")
ax.grid(axis="x")
for bar, v in zip(bars, imp.values):
    ax.text(v+0.001, bar.get_y()+bar.get_height()/2, f"{v:.4f}",
            va="center", fontsize=9, color=TEXT)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/03_feature_importance.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 3")

# ── CHART 4: Risk Score Distribution ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor(BG)

best_model = max(credit_results, key=lambda k: credit_results[k]["roc_auc"])
probs = credit_results[best_model]["y_prob"]
ax = axes[0]; ax.set_facecolor(CARD)
ax.hist(probs[y_te==0], bins=40, alpha=0.7, color=GREEN,
        label="Non-Default", density=True, edgecolor=BG)
ax.hist(probs[y_te==1], bins=40, alpha=0.7, color=RED,
        label="Default", density=True, edgecolor=BG)
ax.axvline(0.5, color=GOLD, lw=2, ls="--", label="Threshold=0.5")
ax.set_xlabel("Default Probability"); ax.set_ylabel("Density")
ax.set_title(f"Risk Score Distribution\n({best_model})", fontweight="bold")
ax.legend(facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.grid(True)

# Credit score vs default probability scatter
ax = axes[1]; ax.set_facecolor(CARD)
sample = np.random.choice(len(X_te), 500, replace=False)
cs = scaler.inverse_transform(X_te_s)[sample, feat_names.index("credit_score")]
pr = probs[sample]
sc = ax.scatter(cs, pr, c=y_te[sample], cmap="RdYlGn_r",
                alpha=0.6, s=20, edgecolors="none")
plt.colorbar(sc, ax=ax, label="Actual Default")
ax.set_xlabel("Credit Score"); ax.set_ylabel("Predicted Default Probability")
ax.set_title("Credit Score vs Default Risk", fontweight="bold")
ax.grid(True)

plt.tight_layout()
plt.savefig(f"{CHART_DIR}/04_risk_score_distribution.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 4")

# ── CHART 5: Confusion Matrices ───────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.patch.set_facecolor(BG)
fig.suptitle("Confusion Matrices — Credit Risk Models",
             fontsize=15, fontweight="bold", color=TEXT)
for ax, (name, res) in zip(axes.flat, credit_results.items()):
    cm = confusion_matrix(y_te, res["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                linewidths=1, linecolor=BG, cbar=False,
                annot_kws={"size":14,"weight":"bold","color":BG})
    ax.set_title(f"{name} — AUC {res['roc_auc']:.1f}%", color=TEXT)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_facecolor(CARD)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/05_confusion_matrices.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 5")

# ── CHART 6: Market Anomaly Detection ─────────────────────────
mkt_idx = market_feats.index
market_ret = market_feats["mean_return"].values
anom_mask  = iso_labels == -1

fig, axes = plt.subplots(3, 1, figsize=(18, 13), sharex=True)
fig.patch.set_facecolor(BG)
fig.suptitle("Market Anomaly Detection — 5-Year Window",
             fontsize=15, fontweight="bold", color=TEXT)

ax = axes[0]; ax.set_facecolor(CARD)
ax.plot(mkt_idx, market_ret, color=BLUE, lw=0.8, alpha=0.85, label="Avg Daily Return")
ax.scatter(mkt_idx[anom_mask], market_ret[anom_mask],
           color=RED, s=40, zorder=5, label="Anomaly (Isolation Forest)", alpha=0.9)
ax.axhline(0, color=MUTED, lw=0.8, ls="--")
ax.set_ylabel("Return"); ax.legend(fontsize=9, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.set_title("Average Market Return + Detected Anomalies", fontweight="bold"); ax.grid(True)

ax = axes[1]; ax.set_facecolor(CARD)
roll_vol = pd.Series(market_ret, index=mkt_idx).rolling(20).std() * np.sqrt(252)
ax.fill_between(mkt_idx, roll_vol, alpha=0.4, color=GOLD)
ax.plot(mkt_idx, roll_vol, color=GOLD, lw=1.2, label="20-Day Rolling Volatility (Ann.)")
ax.scatter(mkt_idx[anom_mask], roll_vol.iloc[np.where(anom_mask)[0]],
           color=RED, s=30, zorder=5, alpha=0.8)
ax.set_ylabel("Ann. Volatility"); ax.legend(fontsize=9, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.set_title("Rolling Volatility", fontweight="bold"); ax.grid(True)

ax = axes[2]; ax.set_facecolor(CARD)
ax.plot(mkt_idx, iso_scores, color=CYAN, lw=0.9, alpha=0.85, label="Anomaly Score")
ax.fill_between(mkt_idx, iso_scores,
                where=(anom_mask), color=RED, alpha=0.5, label="Anomalous Zones")
ax.set_xlabel("Date"); ax.set_ylabel("Score")
ax.legend(fontsize=9, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.set_title("Isolation Forest Anomaly Scores", fontweight="bold"); ax.grid(True)

plt.tight_layout()
plt.savefig(f"{CHART_DIR}/06_market_anomaly_detection.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 6")

# ── CHART 7: Asset Returns Heatmap (calendar) ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor(BG)

ax = axes[0]; ax.set_facecolor(CARD)
monthly = df_ret.resample("ME").sum() * 100
sns.heatmap(monthly.T, ax=ax, cmap="RdYlGn", center=0,
            linewidths=0.3, linecolor=BG,
            annot=False, cbar_kws={"shrink":0.8})
ax.set_title("Monthly Returns Heatmap (%)", fontweight="bold")
ax.set_xlabel("Month"); ax.set_ylabel("Asset")
ax.tick_params(axis='x', rotation=45, labelsize=7)
ax.set_facecolor(CARD)

ax = axes[1]; ax.set_facecolor(CARD)
corr = df_ret.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".3f", cmap="coolwarm",
            ax=ax, linewidths=1, linecolor=BG,
            annot_kws={"size":12, "weight":"bold"},
            cbar_kws={"shrink":0.8})
ax.set_title("Asset Correlation Matrix", fontweight="bold")
ax.set_facecolor(CARD)

plt.tight_layout()
plt.savefig(f"{CHART_DIR}/07_returns_correlation.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 7")

# ── CHART 8: Efficient Frontier ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor(BG)

ax = axes[0]; ax.set_facecolor(CARD)
sc = ax.scatter(port_df["volatility"]*100, port_df["return"]*100,
                c=port_df["sharpe"], cmap="plasma",
                alpha=0.4, s=5)
plt.colorbar(sc, ax=ax, label="Sharpe Ratio")

# Best portfolio
bv = port_df.loc[best_idx, "volatility"]*100
br = port_df.loc[best_idx, "return"]*100
ax.scatter(bv, br, color=GOLD, s=300, zorder=10,
           marker="*", label=f"Max Sharpe ({port_df.loc[best_idx,'sharpe']:.2f})")
ax.set_xlabel("Annualized Volatility (%)"); ax.set_ylabel("Annualized Return (%)")
ax.set_title("Efficient Frontier — 8,000 Random Portfolios", fontweight="bold")
ax.legend(fontsize=10, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.grid(True)

# Best portfolio weights
ax = axes[1]; ax.set_facecolor(CARD)
wedge_colors = PAL[:5]
wedges, texts, autotexts = ax.pie(
    best_w, labels=assets, colors=wedge_colors,
    autopct="%1.1f%%", startangle=90,
    wedgeprops=dict(edgecolor=BG, linewidth=2),
    textprops=dict(color=TEXT, fontsize=11)
)
for at in autotexts:
    at.set_fontsize(10); at.set_fontweight("bold"); at.set_color(BG)
ax.set_title(f"Optimal Portfolio Weights\n"
             f"Sharpe={port_df.loc[best_idx,'sharpe']:.3f}  "
             f"Ret={br:.2f}%  Vol={bv:.2f}%",
             fontweight="bold")

plt.tight_layout()
plt.savefig(f"{CHART_DIR}/08_efficient_frontier.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 8")

# ── CHART 9: Cumulative Returns ───────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(18, 11), sharex=True)
fig.patch.set_facecolor(BG)
fig.suptitle("Cumulative Portfolio & Asset Performance",
             fontsize=15, fontweight="bold", color=TEXT)

ax = axes[0]; ax.set_facecolor(CARD)
cum = (1 + df_ret).cumprod() - 1
for asset, color in zip(assets, PAL):
    ax.plot(cum.index, cum[asset]*100, color=color, lw=1.8, label=asset)
ax.set_ylabel("Cumulative Return (%)")
ax.set_title("Individual Asset Cumulative Returns", fontweight="bold")
ax.legend(facecolor=CARD, edgecolor=BORD, labelcolor=TEXT, ncol=5)
ax.grid(True); ax.axhline(0, color=MUTED, lw=0.8, ls="--")
ax.fill_between(cum.index, cum.min(axis=1)*100, 0, alpha=0.05, color=RED)

ax = axes[1]; ax.set_facecolor(CARD)
opt_daily = (df_ret * best_w).sum(axis=1)
equal_daily = df_ret.mean(axis=1)
opt_cum   = ((1 + opt_daily).cumprod() - 1) * 100
equal_cum = ((1 + equal_daily).cumprod() - 1) * 100
ax.plot(opt_cum.index, opt_cum, color=GOLD, lw=2.5, label="Optimal Portfolio")
ax.plot(equal_cum.index, equal_cum, color=BLUE, lw=2, ls="--", label="Equal-Weight Portfolio")
ax.fill_between(opt_cum.index, opt_cum, equal_cum,
                where=(opt_cum > equal_cum), alpha=0.15, color=GREEN, label="Outperformance")
ax.set_ylabel("Cumulative Return (%)"); ax.set_xlabel("Date")
ax.set_title("Optimal vs Equal-Weight Portfolio", fontweight="bold")
ax.legend(facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.grid(True)

plt.tight_layout()
plt.savefig(f"{CHART_DIR}/09_cumulative_returns.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 9")

# ── CHART 10: PCA + Risk Score Dashboard ──────────────────────
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor(BG)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# PCA of credit features
ax = fig.add_subplot(gs[0, :2]); ax.set_facecolor(CARD)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(scaler.transform(X_cr))
sc = ax.scatter(X_pca[y_cr==0, 0], X_pca[y_cr==0, 1],
                color=GREEN, alpha=0.3, s=8, label="No Default")
ax.scatter(X_pca[y_cr==1, 0], X_pca[y_cr==1, 1],
           color=RED, alpha=0.3, s=8, label="Default")
ax.set_title(f"PCA — Credit Risk Space\n"
             f"Explained Variance: {pca.explained_variance_ratio_.sum()*100:.1f}%",
             fontweight="bold")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.legend(facecolor=CARD, edgecolor=BORD, labelcolor=TEXT, markerscale=3)
ax.grid(True)

# Radar chart — model comparison
ax = fig.add_subplot(gs[0, 2], polar=True); ax.set_facecolor(CARD)
cats = ["AUC", "F1", "Avg\nPrec", "Acc", "CV"]
N = len(cats)
angles = [n/N*2*np.pi for n in range(N)] + [0]
ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats, color=TEXT, size=10)
ax.set_ylim(55, 100); ax.yaxis.set_tick_params(labelcolor=MUTED)
ax.spines["polar"].set_color(BORD); ax.grid(color=BORD, ls="--", alpha=0.6)
for (name, res), color in zip(credit_results.items(), PAL):
    vals = [res["roc_auc"],res["f1"],res["avg_prec"],res["accuracy"],res["cv_auc"]] + [res["roc_auc"]]
    ax.plot(angles, vals, color=color, lw=2, label=name[:12])
    ax.fill(angles, vals, color=color, alpha=0.06)
ax.set_title("Credit Model\nRadar", fontsize=11, fontweight="bold", color=TEXT, pad=15)
ax.legend(loc="upper right", bbox_to_anchor=(1.6, 1.1),
          facecolor=CARD, edgecolor=BORD, labelcolor=TEXT, fontsize=8)

# Distribution of debt-to-income ratio
ax = fig.add_subplot(gs[1, 0]); ax.set_facecolor(CARD)
ax.hist(df_credit[df_credit.default==0]["debt_to_income"], bins=40,
        alpha=0.7, color=GREEN, density=True, label="No Default", edgecolor=BG)
ax.hist(df_credit[df_credit.default==1]["debt_to_income"], bins=40,
        alpha=0.7, color=RED, density=True, label="Default", edgecolor=BG)
ax.set_title("Debt-to-Income Distribution", fontweight="bold")
ax.set_xlabel("Ratio"); ax.legend(fontsize=9, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.grid(True)

# Credit score vs income scatter
ax = fig.add_subplot(gs[1, 1]); ax.set_facecolor(CARD)
sample2 = rng.choice(len(df_credit), 1000, replace=False)
sc2 = ax.scatter(df_credit["credit_score"].iloc[sample2],
                  df_credit["income"].iloc[sample2],
                  c=df_credit["default_prob"].iloc[sample2],
                  cmap="RdYlGn_r", alpha=0.6, s=15)
plt.colorbar(sc2, ax=ax, label="Default Probability")
ax.set_xlabel("Credit Score"); ax.set_ylabel("Annual Income ($)")
ax.set_title("Credit Score vs Income\nColored by Risk", fontweight="bold"); ax.grid(True)

# Rolling Sharpe ratio
ax = fig.add_subplot(gs[1, 2]); ax.set_facecolor(CARD)
roll_ret = opt_daily.rolling(60).mean() * 252
roll_vl  = opt_daily.rolling(60).std() * np.sqrt(252)
roll_sharpe = (roll_ret - rf_rate*252) / roll_vl
ax.plot(roll_sharpe.index, roll_sharpe, color=GOLD, lw=1.5, label="Rolling Sharpe (60D)")
ax.axhline(0, color=MUTED, lw=1, ls="--")
ax.fill_between(roll_sharpe.index, roll_sharpe, 0,
                where=(roll_sharpe > 0), alpha=0.2, color=GREEN)
ax.fill_between(roll_sharpe.index, roll_sharpe, 0,
                where=(roll_sharpe < 0), alpha=0.2, color=RED)
ax.set_title("Rolling 60-Day Sharpe Ratio", fontweight="bold")
ax.set_xlabel("Date"); ax.legend(fontsize=9, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT)
ax.grid(True)

plt.savefig(f"{CHART_DIR}/10_composite_dashboard.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(); print("  ✓ Chart 10")

# ── Save summary ──────────────────────────────────────────────
summary = {
    "credit_risk": {k: {m: v[m] for m in ("accuracy","f1","roc_auc","avg_prec","cv_auc")}
                    for k, v in credit_results.items()},
    "anomaly_detection": {
        "isolation_forest_anomalies": int(n_anomalies),
        "zscore_anomalies": int(z_anomaly.sum()),
        "total_days": int(len(iso_labels)),
        "anomaly_rate_pct": round(n_anomalies/len(iso_labels)*100, 2)
    },
    "portfolio": {
        "best_sharpe": round(port_df["sharpe"].max(), 4),
        "best_return_pct": round(float(port_df.loc[best_idx,"return"])*100, 2),
        "best_volatility_pct": round(float(port_df.loc[best_idx,"volatility"])*100, 2),
        "optimal_weights": {a: round(float(w),4) for a,w in zip(assets, best_w)}
    }
}
with open(os.path.join(CHART_DIR, "..", "results.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\n🎉  FinRisk AI pipeline complete!")
print(f"     → {len(os.listdir(CHART_DIR))} charts saved to charts/")
print(f"     → results.json saved")
print("\n  TOP CREDIT MODEL:", max(credit_results, key=lambda k: credit_results[k]["roc_auc"]))
print(f"  BEST SHARPE:     {summary['portfolio']['best_sharpe']}")
print(f"  ANOMALIES FOUND: {summary['anomaly_detection']['isolation_forest_anomalies']}")
