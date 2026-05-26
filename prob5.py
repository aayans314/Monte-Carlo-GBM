"""
Question 5 – Stock A vs Stock B
Outputs:
  1. q5_fan_plot.gif          – animated fan chart only (wide, clean)
  2. q5_dist_stock_a.png      – terminal price histogram, Stock A
  3. q5_dist_stock_b.png      – terminal price histogram, Stock B
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import warnings
warnings.filterwarnings("ignore")


LABELS       = ["Stock A", "Stock B"]
COLORS       = ["#1A56DB", "#E02424"]       
FILL_COLORS  = ["#93C5FD", "#FCA5A5"]        
HORIZON_DAYS = 126
N_PATHS      = 600
PATHS_TO_SHOW= 70
S0           = 100.0
THRESHOLD    = 90.0
SEED         = 42
FPS          = 22

PARAMS = {
    "Stock A": dict(mu=0.000953, sigma=0.018420),
    "Stock B": dict(mu=0.001247, sigma=0.034810),
}

t = np.arange(HORIZON_DAYS + 1)


def simulate(mu, sigma, n=N_PATHS):
    Z    = np.random.normal(size=(HORIZON_DAYS, n))
    inc  = (mu - 0.5 * sigma**2) + sigma * Z
    logs = np.vstack([np.zeros(n), np.cumsum(inc, axis=0)])
    return S0 * np.exp(logs)

stats = {}
for label in LABELS:
    h = PARAMS[label]
    p = simulate(h["mu"], h["sigma"])
    terminal = p[-1]
    stats[label] = {
        "mu"       : h["mu"],
        "sigma"    : h["sigma"],
        "paths"    : p,
        "terminal" : terminal,
        "E_val"    : terminal.mean(),
        "prob_loss": np.mean(terminal < THRESHOLD),
        "prob_gain": np.mean(terminal >= S0),
        "p25" : np.percentile(p, 25, axis=1),
        "p50" : np.percentile(p, 50, axis=1),
        "p75" : np.percentile(p, 75, axis=1),
    }
    print(f"{label}  mu={h['mu']:.6f}  sigma={h['sigma']:.6f}  "
          f"E[S_T]={stats[label]['E_val']:.2f}  "
          f"P(below 90)={stats[label]['prob_loss']:.2%}")




dist_files = {"Stock A": "q5_dist_stock_a.png", "Stock B": "q5_dist_stock_b.png"}

for label in LABELS:
    s   = stats[label]
    col = COLORS[LABELS.index(label)]
    fcol= FILL_COLORS[LABELS.index(label)]

    fig_d, ax_d = plt.subplots(figsize=(8, 5), facecolor="white")
    ax_d.set_facecolor("#F8FAFC")
    for spine in ax_d.spines.values():
        spine.set_edgecolor("#CBD5E1")
    ax_d.tick_params(colors="#374151", labelsize=10)
    ax_d.grid(alpha=0.4, color="#CBD5E1", linewidth=0.7, axis="y")

    counts, edges = np.histogram(s["terminal"], bins=55)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width   = (edges[1] - edges[0]) * 0.88

    ax_d.bar(centers, counts, width=width, color=fcol, edgecolor=col,
             linewidth=0.7, alpha=0.9, label="Simulated terminal prices")

    ax_d.axvline(THRESHOLD,  color="#D97706", linewidth=2.0,
                 linestyle=":", label="Threshold: 90  (-10%)")
    ax_d.axvline(S0,         color="#6B7280", linewidth=1.5,
                 linestyle="--", label="Starting price: 100")
    ax_d.axvline(s["E_val"], color=col, linewidth=2.5,
                 label=f"E[S_T] = {s['E_val']:.2f}")

    # Shade loss region
    loss_mask = centers < THRESHOLD
    ax_d.bar(centers[loss_mask], counts[loss_mask], width=width,
             color="#FCD34D", edgecolor="#D97706", linewidth=0.7,
             alpha=0.75, label=f"P(below 90) = {s['prob_loss']:.2%}")

    ax_d.set_xlim(edges[0], edges[-1])
    ax_d.set_ylim(0, counts.max() * 1.22)
    ax_d.set_title(f"{label}  -  Terminal Price Distribution  (Day {HORIZON_DAYS})",
                   fontsize=13, fontweight="bold", color=col, pad=8)
    ax_d.set_xlabel("Normalized Price at Day 126", fontsize=11, color="#374151")
    ax_d.set_ylabel("Count", fontsize=11, color="#374151")
    ax_d.legend(fontsize=9.5, facecolor="white", edgecolor="#CBD5E1",
                loc="upper right")

    # Parameter box inside plot
    param_text = (
        f"mu  = {s['mu']:.5f}\n"
        f"sigma = {s['sigma']:.5f}\n"
        f"E[S_T] = {s['E_val']:.2f}\n"
        f"P(gain)  = {s['prob_gain']:.1%}\n"
        f"P(loss)  = {s['prob_loss']:.1%}"
    )
    ax_d.text(0.02, 0.97, param_text, transform=ax_d.transAxes,
              fontsize=9.5, va="top", ha="left", color=col,
              bbox=dict(facecolor="white", edgecolor=col,
                        boxstyle="round,pad=0.5", alpha=0.95, linewidth=1.4))

    fig_d.tight_layout()
    fname = dist_files[label]
    fig_d.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig_d)
    print(f"Saved: {fname}")



fig, ax = plt.subplots(figsize=(14, 6), facecolor="white")
ax.set_facecolor("#F8FAFC")
ax.tick_params(colors="#374151", labelsize=10)
ax.grid(alpha=0.4, color="#CBD5E1", linewidth=0.7)
for spine in ax.spines.values():
    spine.set_edgecolor("#CBD5E1")

all_vals = np.concatenate([stats[lb]["paths"] for lb in LABELS])
ylo = min(all_vals.min() * 0.93, THRESHOLD * 0.88)
yhi = all_vals.max() * 1.07

ax.set_xlim(0, HORIZON_DAYS)
ax.set_ylim(ylo, yhi)
ax.set_xlabel("Trading Days", fontsize=12, color="#374151")
ax.set_ylabel("Normalized Price", fontsize=12, color="#374151")
ax.set_title(
    "Question 5  -  GBM Monte Carlo: Both Stocks Normalized to 100  (126-Day Horizon)",
    fontsize=13, fontweight="bold", color="#111827", pad=10
)


ax.axhline(S0,        color="#6B7280", linewidth=1.6, linestyle="--",
           label="Starting price (100)", zorder=2)
ax.axhline(THRESHOLD, color="#D97706", linewidth=2.0, linestyle=":",
           label="Downside threshold: 90  (-10%)", zorder=2)
ax.axhspan(ylo, THRESHOLD, color="#FEF9C3", alpha=0.45, zorder=0)

spaghetti    = {}
median_lines = {}
shade_objs   = {}
param_boxes  = {}

box_positions = [
    dict(x=0.02, y=0.97, ha="left"),   # Stock A – top left
    dict(x=0.98, y=0.97, ha="right"),  # Stock B – top right
]

for idx, label in enumerate(LABELS):
    col  = COLORS[idx]
    fcol = FILL_COLORS[idx]
    s    = stats[label]
    pos  = box_positions[idx]

    # Spaghetti
    spaghetti[label] = [
        ax.plot([], [], color=col, alpha=0.22, linewidth=0.9)[0]
        for _ in range(min(PATHS_TO_SHOW, N_PATHS))
    ]

    # Median
    ml, = ax.plot([], [], color=col, linewidth=2.8,
                  label=f"{label} median", zorder=5)
    median_lines[label] = ml

    # IQR shade
    shade_objs[label] = ax.fill_between([], [], [], color=fcol, alpha=0.55, zorder=1)

    # Static parameter box (shown from frame 0, no day counter)
    param_text = (
        f"{label}\n"
        f"mu    = {s['mu']:.5f}\n"
        f"sigma = {s['sigma']:.5f}\n"
        f"E[S_T]  = {s['E_val']:.2f}\n"
        f"P(gain) = {s['prob_gain']:.1%}\n"
        f"P(loss) = {s['prob_loss']:.1%}"
    )
    param_boxes[label] = ax.text(
        pos["x"], pos["y"], param_text,
        transform=ax.transAxes,
        fontsize=10, color=col, va="top", ha=pos["ha"],
        bbox=dict(facecolor="white", edgecolor=col,
                  boxstyle="round,pad=0.55", alpha=0.95, linewidth=1.8)
    )

ax.legend(loc="lower right", fontsize=9.5, facecolor="white", edgecolor="#CBD5E1")
fig.tight_layout()


def init():
    for label in LABELS:
        for ln in spaghetti[label]:
            ln.set_data([], [])
        median_lines[label].set_data([], [])

def update(frame):
    x = t[:frame + 1]
    for idx, label in enumerate(LABELS):
        s    = stats[label]
        p    = s["paths"]
        fcol = FILL_COLORS[idx]

        for j, ln in enumerate(spaghetti[label]):
            ln.set_data(x, p[:frame + 1, j])

        median_lines[label].set_data(x, s["p50"][:frame + 1])

        shade_objs[label].remove()
        shade_objs[label] = ax.fill_between(
            x, s["p25"][:frame + 1], s["p75"][:frame + 1],
            color=fcol, alpha=0.55, zorder=1
        )

ani = animation.FuncAnimation(
    fig, update,
    frames=HORIZON_DAYS + 1,
    init_func=init,
    interval=1000 / FPS,
    blit=False
)

gif_name = "q5_fan_plot.gif"
print(f"\nRendering -> {gif_name} ...")
ani.save(gif_name, writer="pillow", fps=FPS, dpi=120)
print(f"Saved: {gif_name}")
plt.close(fig)