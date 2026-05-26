"""
Question 4 – GBM Prediction vs Actual S&P 500
Calibrate GBM on historical data, simulate from 6 months ago, compare to reality.
Output: q4_prediction_fan.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, kurtosis, skew
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

TICKER      = "^GSPC"
TRAIN_START = "2015-01-01"
SPLIT_DATE  = "2025-11-15"   # model starts here
END_DATE    = "2026-05-15"   # today
N_PATHS     = 1000
SEED        = 42

np.random.seed(SEED)

# ── Download ─────────────────────────────────────────────────────────────────
print("Downloading S&P 500...")
raw    = yf.download(TICKER, start=TRAIN_START, end=END_DATE,
                     progress=False, auto_adjust=True)
prices = raw["Close"].dropna()

train_prices = prices[prices.index <  SPLIT_DATE]
eval_prices  = prices[prices.index >= SPLIT_DATE]

# Estimate parameters from training window
lr        = np.log(train_prices / train_prices.shift(1)).dropna().values
mu_hat    = float(lr.mean())
sigma_hat = float(lr.std())
S0        = float(eval_prices.iloc[0])
horizon   = len(eval_prices) - 1

print(f"mu={mu_hat:.6f}  sigma={sigma_hat:.6f}  S0={S0:,.2f}  horizon={horizon} days")

# ── Simulate ─────────────────────────────────────────────────────────────────
Z   = np.random.normal(size=(horizon, N_PATHS))
inc = (mu_hat - 0.5 * sigma_hat**2) + sigma_hat * Z
log_paths = np.vstack([np.zeros(N_PATHS), np.cumsum(inc, axis=0)])
sim_paths = S0 * np.exp(log_paths)

t = np.arange(horizon + 1)

p5  = np.percentile(sim_paths, 5,  axis=1)
p25 = np.percentile(sim_paths, 25, axis=1)
p50 = np.percentile(sim_paths, 50, axis=1)
p75 = np.percentile(sim_paths, 75, axis=1)
p95 = np.percentile(sim_paths, 95, axis=1)

actual_path = eval_prices.iloc[:horizon+1].values
t_actual    = np.arange(len(actual_path))
actual_final = float(actual_path[-1])
gbm_median_final = float(p50[-1])

print(f"Actual final:     {actual_final:,.2f}  ({(actual_final/S0 - 1)*100:+.1f}%)")
print(f"GBM median final: {gbm_median_final:,.2f}  ({(gbm_median_final/S0 - 1)*100:+.1f}%)")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")
ax.set_facecolor("#F8FAFC")
ax.tick_params(colors="#374151", labelsize=9)
ax.grid(alpha=0.35, color="#CBD5E1", linewidth=0.7)
for spine in ax.spines.values():
    spine.set_edgecolor("#CBD5E1")

# Fan bands
ax.fill_between(t, p5,  p95, color="#93C5FD", alpha=0.20, label="5th–95th percentile")
ax.fill_between(t, p25, p75, color="#93C5FD", alpha=0.45, label="IQR (25th–75th)")

# Spaghetti
for i in range(120):
    ax.plot(t, sim_paths[:, i], color="#1A56DB", alpha=0.06, linewidth=0.7)

# GBM median
ax.plot(t, p50, color="#1A56DB", linewidth=2.2, label="GBM median", zorder=4)

# Actual path
ax.plot(t_actual, actual_path, color="#E02424", linewidth=2.5,
        zorder=5, label="Actual S&P 500")

# Starting price marker
ax.plot(0, S0, "o", color="#374151", markersize=7, zorder=6)
ax.axhline(S0, color="#6B7280", linewidth=1.2, linestyle="--",
           alpha=0.5, label=f"Starting price: {S0:,.0f}")

# Endpoint annotations
ax.annotate(f"Actual: {actual_final:,.0f}\n({(actual_final/S0-1)*100:+.1f}%)",
            xy=(len(actual_path)-1, actual_final),
            xytext=(len(actual_path)-25, actual_final + (actual_final - S0)*0.3 + 50),
            fontsize=9.5, color="#E02424",
            arrowprops=dict(arrowstyle="-|>", color="#E02424", lw=1.3),
            bbox=dict(facecolor="white", edgecolor="#E02424",
                      boxstyle="round,pad=0.35", alpha=0.92))

ax.annotate(f"GBM median: {gbm_median_final:,.0f}\n({(gbm_median_final/S0-1)*100:+.1f}%)",
            xy=(horizon, gbm_median_final),
            xytext=(horizon-30, gbm_median_final - (actual_final - S0)*0.3 - 50),
            fontsize=9.5, color="#1A56DB",
            arrowprops=dict(arrowstyle="-|>", color="#1A56DB", lw=1.3),
            bbox=dict(facecolor="white", edgecolor="#1A56DB",
                      boxstyle="round,pad=0.35", alpha=0.92))

# Stats box
pct = float(np.mean(sim_paths[-1] <= actual_final) * 100)
ax.text(0.02, 0.97,
        f"Calibrated on: {TRAIN_START} to {SPLIT_DATE}\n"
        f"mu = {mu_hat:.5f}   sigma = {sigma_hat:.5f}\n"
        f"Actual outcome: {pct:.0f}th percentile of GBM",
        transform=ax.transAxes, fontsize=9.5, va="top",
        bbox=dict(facecolor="white", edgecolor="#CBD5E1",
                  boxstyle="round,pad=0.45", alpha=0.95))

ax.set_xlim(0, horizon)
ax.set_xlabel("Trading Days since Nov 15, 2025", fontsize=11, color="#374151")
ax.set_ylabel("S&P 500 Price", fontsize=11, color="#374151")
ax.set_title("Question 4  —  What GBM Predicted vs What Actually Happened\n"
             "GBM calibrated Nov 2025, evaluated through May 2026",
             fontsize=12, fontweight="bold", color="#111827", pad=8)
ax.legend(fontsize=9.5, facecolor="white", edgecolor="#CBD5E1", loc="upper left")

fig.tight_layout()
fig.savefig("q4_prediction_fan.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved: q4_prediction_fan.png")