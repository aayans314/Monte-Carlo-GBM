"""
Question 6 – Buy Now vs Wait Strategy
Outputs:
  q6_wait_fan.gif        – animated fan showing waiting window + triggered paths
  q6_wait_comparison.png – E[wealth] and P(gain) across threshold sweep
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────── parameters ────────────────────────────────────
# SEED         = 42
N_PATHS      = 800
HORIZON      = 126
WAIT_DAYS    = 21          # one trading month
S0           = 100.0
ENTRY_L      = 95.0        # threshold shown in GIF
THRESHOLDS   = np.arange(91, 100)   # sweep for comparison chart
MU           = 0.000953    # Stock A parameters
SIGMA        = 0.018420
FPS          = 22
# ────────────────────────────────────────────────────────────────────────────

# np.random.seed(SEED)

BLUE   = "#1A56DB"
GREEN  = "#16A34A"
GRAY   = "#94A3B8"
ORANGE = "#D97706"
RED    = "#E02424"

# ── 1. Simulate paths ───────────────────────────────────────────────────────
t = np.arange(HORIZON + 1)
Z   = np.random.normal(size=(HORIZON, N_PATHS))
inc = (MU - 0.5 * SIGMA**2) + SIGMA * Z
paths = S0 * np.exp(np.vstack([np.zeros(N_PATHS), np.cumsum(inc, axis=0)]))

# ── 2. Strategy evaluation ──────────────────────────────────────────────────
def eval_wait(paths, L, wait=WAIT_DAYS):
    N = paths.shape[1]
    terminal   = np.zeros(N)
    triggered  = np.zeros(N, dtype=bool)
    entry_days = np.zeros(N, dtype=int)

    for i in range(N):
        hits = np.where(paths[1:wait+1, i] <= L)[0]
        if len(hits) > 0:
            t_e = hits[0] + 1
            entry_price    = paths[t_e, i]
            terminal[i]    = (S0 / entry_price) * paths[-1, i]
            triggered[i]   = True
            entry_days[i]  = t_e
        else:
            terminal[i] = S0   # stay in cash

    return terminal, triggered, entry_days

# Buy-now terminal values
terminal_now = paths[-1]

# Wait strategy at ENTRY_L for GIF
term_wait_gif, triggered_gif, edays_gif = eval_wait(paths, ENTRY_L)

# Sweep across thresholds for comparison chart
sweep = []
for L in THRESHOLDS:
    tw, tr, _ = eval_wait(paths, L)
    sweep.append({
        "L"           : L,
        "E_wait"      : tw.mean(),
        "E_now"       : terminal_now.mean(),
        "P_gain_wait" : np.mean(tw > S0),
        "P_gain_now"  : np.mean(terminal_now > S0),
        "P_triggered" : tr.mean(),
        "P_loss_wait" : np.mean(tw < 90),
        "P_loss_now"  : np.mean(terminal_now < 90),
    })

# ════════════════════════════════════════════════════════════════════════════
# OUTPUT 1 – Comparison chart (static PNG)
# ════════════════════════════════════════════════════════════════════════════
Ls       = [s["L"]           for s in sweep]
E_wait   = [s["E_wait"]      for s in sweep]
Pg_wait  = [s["P_gain_wait"] for s in sweep]
Pg_now   = sweep[0]["P_gain_now"]
E_now    = sweep[0]["E_now"]
P_trig   = [s["P_triggered"] for s in sweep]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
fig.suptitle("Question 6  —  Buy Now vs Wait: Sweeping Entry Threshold",
             fontsize=13, fontweight="bold", color="#111827", y=1.01)

def style(ax):
    ax.set_facecolor("#F8FAFC")
    ax.tick_params(colors="#374151", labelsize=9)
    ax.grid(alpha=0.4, color="#CBD5E1", linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")

# Panel A – Expected terminal wealth
ax = axes[0]
style(ax)
ax.plot(Ls, E_wait, color=GREEN, linewidth=2.5, marker="o",
        markersize=6, label="Wait strategy  E[wealth]")
ax.axhline(E_now, color=BLUE, linewidth=2.0, linestyle="--",
           label=f"Buy now  E[wealth] = {E_now:.2f}")
ax.axhline(S0, color=GRAY, linewidth=1.3, linestyle=":",
           label="Break-even (100)")

# Shade where waiting beats buying now
for i in range(len(Ls)-1):
    if E_wait[i] > E_now:
        ax.axvspan(Ls[i]-0.5, Ls[i]+0.5, color=GREEN, alpha=0.10)

ax.set_xlabel("Entry Threshold L", fontsize=11, color="#374151")
ax.set_ylabel("Expected Terminal Wealth", fontsize=11, color="#374151")
ax.set_title("Expected Wealth", fontsize=11, fontweight="bold", color="#111827")
ax.set_xticks(Ls)
ax.legend(fontsize=9, facecolor="white", edgecolor="#CBD5E1")

# Panel B – P(gain) and P(entry triggered)
ax = axes[1]
style(ax)
ax2 = ax.twinx()
ax2.set_facecolor("#F8FAFC")

ax.plot(Ls, [p*100 for p in Pg_wait], color=GREEN, linewidth=2.5,
        marker="o", markersize=6, label="P(gain) — wait")
ax.axhline(Pg_now*100, color=BLUE, linewidth=2.0, linestyle="--",
           label=f"P(gain) — buy now = {Pg_now:.1%}")

ax2.plot(Ls, [p*100 for p in P_trig], color=ORANGE, linewidth=2.0,
         linestyle="-.", marker="s", markersize=5, label="P(entry triggered)")
ax2.set_ylabel("P(entry triggered)  %", fontsize=10, color=ORANGE)
ax2.tick_params(axis="y", colors=ORANGE, labelsize=9)
ax2.spines["right"].set_edgecolor(ORANGE)

ax.set_xlabel("Entry Threshold L", fontsize=11, color="#374151")
ax.set_ylabel("Probability of Gain  %", fontsize=11, color="#374151")
ax.set_title("P(gain) vs P(entry triggered)", fontsize=11,
             fontweight="bold", color="#111827")
ax.set_xticks(Ls)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2,
          fontsize=9, facecolor="white", edgecolor="#CBD5E1")

fig.tight_layout()
fig.savefig("q6_wait_comparison_noseed.png", dpi=150, bbox_inches="tight",
            facecolor="white")
plt.close(fig)
print("Saved: q6_wait_comparison.png")


# ════════════════════════════════════════════════════════════════════════════
# OUTPUT 2 – Animated fan GIF
# ════════════════════════════════════════════════════════════════════════════
SHOW_N = 80
triggered_idx   = np.where(triggered_gif)[0][:SHOW_N//2]
untriggered_idx = np.where(~triggered_gif)[0][:SHOW_N//2]

fig, ax = plt.subplots(figsize=(12, 9), facecolor="white")
ax.set_facecolor("#F8FAFC")
ax.tick_params(colors="#374151", labelsize=10)
ax.grid(alpha=0.35, color="#CBD5E1", linewidth=0.7)
for spine in ax.spines.values():
    spine.set_edgecolor("#CBD5E1")

all_shown = paths[:, np.concatenate([triggered_idx, untriggered_idx])]
ylo = all_shown.min() * 0.93
yhi = all_shown.max() * 1.06
ax.set_xlim(0, HORIZON)
ax.set_ylim(ylo, yhi)
ax.set_xlabel("Trading Days", fontsize=12, color="#374151")
ax.set_ylabel("Normalized Price", fontsize=12, color="#374151")

# Waiting window shade
ax.axvspan(0, WAIT_DAYS, color="#FEF9C3", alpha=0.55, zorder=0,
           label=f"Waiting window (days 0-{WAIT_DAYS})")
ax.axvline(WAIT_DAYS, color=ORANGE, linewidth=1.8,
           linestyle="--", zorder=2)
ax.text(WAIT_DAYS + 1, yhi * 0.97, "Decision\ndeadline",
        fontsize=8.5, color=ORANGE, va="top",
        bbox=dict(facecolor="white", edgecolor=ORANGE,
                  boxstyle="round,pad=0.3", alpha=0.9))

# Reference lines
ax.axhline(S0,      color=GRAY,   linewidth=1.5, linestyle="--",
           label="Starting price (100)")
ax.axhline(ENTRY_L, color=RED,    linewidth=2.0, linestyle=":",
           label=f"Entry threshold L = {ENTRY_L:.0f}")

# Triggered paths (green)
trig_lines = [
    ax.plot([], [], color=GREEN, alpha=0.30, linewidth=0.9)[0]
    for _ in triggered_idx
]
# Untriggered paths (gray)
untrig_lines = [
    ax.plot([], [], color=GRAY, alpha=0.20, linewidth=0.8)[0]
    for _ in untriggered_idx
]
# Medians
med_now,  = ax.plot([], [], color=BLUE,  linewidth=2.8, zorder=5,
                    label="Buy-now median")
med_wait, = ax.plot([], [], color=GREEN, linewidth=2.8, zorder=5,
                    linestyle="-", label="Wait strategy median (triggered paths)")

# Info box
info = ax.text(
    0.02, 0.97, "",
    transform=ax.transAxes, fontsize=10,
    color="#111827", va="top", ha="left",
    bbox=dict(facecolor="white", edgecolor="#CBD5E1",
              boxstyle="round,pad=0.5", alpha=0.95, linewidth=1.4)
)

# Legend patches
legend_patches = [
    mpatches.Patch(color=GREEN, alpha=0.6, label=f"Triggered entry at L={ENTRY_L:.0f}  (n={len(triggered_idx)})"),
    mpatches.Patch(color=GRAY,  alpha=0.5, label=f"No entry — stayed in cash       (n={len(untriggered_idx)})"),
]
ax.legend(handles=legend_patches +
          [ax.get_lines()[i] for i in range(len(ax.get_lines()))
           if ax.get_lines()[i].get_label() in
           ["Starting price (100)", f"Entry threshold L = {ENTRY_L:.0f}",
            "Buy-now median", "Wait strategy median (triggered paths)",
            f"Waiting window (days 0-{WAIT_DAYS})"]],
          fontsize=8.5, facecolor="white", edgecolor="#CBD5E1",
          loc="lower right")

# Precompute medians
buy_now_median  = np.percentile(paths, 50, axis=1)
wait_wealth     = np.zeros_like(paths)   # per-path wait terminal (not used for fan)

# Median of triggered path values (as prices, not wealth)
if len(triggered_idx) > 0:
    wait_median = np.percentile(paths[:, triggered_idx], 50, axis=1)
else:
    wait_median = buy_now_median

fig.tight_layout()

def init():
    for ln in trig_lines + untrig_lines:
        ln.set_data([], [])
    med_now.set_data([], [])
    med_wait.set_data([], [])
    info.set_text("")

def update(frame):
    x = t[:frame + 1]

    for ln, idx in zip(trig_lines, triggered_idx):
        ln.set_data(x, paths[:frame + 1, idx])
    for ln, idx in zip(untrig_lines, untriggered_idx):
        ln.set_data(x, paths[:frame + 1, idx])

    med_now.set_data(x, buy_now_median[:frame + 1])

    # Only show wait median after waiting window
    if frame >= WAIT_DAYS and len(triggered_idx) > 0:
        med_wait.set_data(x, wait_median[:frame + 1])

    # Stats
    n_trig_so_far = np.sum(
        np.any(paths[1:min(frame+1, WAIT_DAYS+1), :] <= ENTRY_L, axis=0)
    ) if frame > 0 else 0

    cur_E_now  = paths[frame].mean()
    # Current E[wait wealth]: triggered → actual price, untriggered → 100
    cur_E_wait = term_wait_gif.mean() if frame == HORIZON else (
        np.where(triggered_gif,
                 (S0 / paths[np.minimum(edays_gif, frame), np.arange(N_PATHS)])
                 * paths[frame],
                 S0).mean()
    )

    info.set_text(
        f"Day {frame}\n"
        f"Buy-now   median: {buy_now_median[frame]:.2f}\n"
        f"Triggered so far: {n_trig_so_far} / {N_PATHS}  "
        f"({n_trig_so_far/N_PATHS:.1%})\n"
        f"Final P(triggered at L={ENTRY_L:.0f}): "
        f"{triggered_gif.mean():.1%}"
    )

ani = animation.FuncAnimation(
    fig, update, frames=HORIZON + 1,
    init_func=init, interval=1000/FPS, blit=False
)

print("Rendering -> q6_wait_fan.gif ...")
ani.save("q6_wait_fan_noseed.gif", writer="pillow", fps=FPS, dpi=120)
print("Saved: q6_wait_fan.gif")
plt.close(fig)