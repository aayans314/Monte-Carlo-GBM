
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

N_STEPS   = 500
N_WALKS   = 4
SEED      = 42
FPS       = 30
GIF_NAME  = "random_walk_2d.gif"

COLORS    = ["#1A56DB", "#E02424", "#16A34A", "#9333EA"] 

np.random.seed(SEED)

walks = []
for _ in range(N_WALKS):
    angles = np.random.uniform(0, 2 * np.pi, N_STEPS)
    dx = np.cos(angles)
    dy = np.sin(angles)
    x  = np.concatenate([[0], np.cumsum(dx)])
    y  = np.concatenate([[0], np.cumsum(dy)])
    walks.append((x, y))


all_x = np.concatenate([w[0] for w in walks])
all_y = np.concatenate([w[1] for w in walks])
pad   = max(np.ptp(all_x), np.ptp(all_y)) * 0.08
xlo, xhi = all_x.min() - pad, all_x.max() + pad
ylo, yhi = all_y.min() - pad, all_y.max() + pad

fig, ax = plt.subplots(figsize=(9, 9), facecolor="white")
ax.set_facecolor("#F8FAFC")
ax.tick_params(colors="#374151", labelsize=9)
ax.grid(alpha=0.4, color="#CBD5E1", linewidth=0.7)
for spine in ax.spines.values():
    spine.set_edgecolor("#CBD5E1")

ax.set_xlim(xlo, xhi)
ax.set_ylim(ylo, yhi)
ax.set_xlabel("X position", fontsize=12, color="#374151")
ax.set_ylabel("Y position", fontsize=12, color="#374151")
ax.set_aspect("equal")


ax.plot(0, 0, "o", color="#374151", markersize=7, zorder=6, label="Origin")


lines      = []   # trail
head_dots  = []   # current position dot
start_dots = []   # starting dot per walk

for i, (x, y) in enumerate(walks):
    col = COLORS[i]
    ln, = ax.plot([], [], color=col, linewidth=1.2, alpha=0.7)
    hd, = ax.plot([], [], "o", color=col, markersize=8, zorder=5)
    ax.plot(0, 0, "o", color=col, markersize=5, alpha=0.5, zorder=4)
    lines.append(ln)
    head_dots.append(hd)


step_text = ax.text(
    0.02, 0.97, "",
    transform=ax.transAxes,
    fontsize=11, color="#374151", va="top", ha="left",
    bbox=dict(facecolor="white", edgecolor="#CBD5E1",
              boxstyle="round,pad=0.45", alpha=0.95, linewidth=1.2)
)


dist_texts = []
for i, col in enumerate(COLORS):
    dt = ax.text(
        0.02, 0.88 - i * 0.09, "",
        transform=ax.transAxes,
        fontsize=9.5, color=col, va="top", ha="left",
        bbox=dict(facecolor="white", edgecolor=col,
                  boxstyle="round,pad=0.35", alpha=0.90, linewidth=1.1)
    )
    dist_texts.append(dt)

ax.legend(loc="upper right", fontsize=9, facecolor="white", edgecolor="#CBD5E1")
fig.tight_layout()



def init():
    for ln in lines:
        ln.set_data([], [])
    for hd in head_dots:
        hd.set_data([], [])
    step_text.set_text("")
    for dt in dist_texts:
        dt.set_text("")

def update(frame):
    step_text.set_text(f"Step {frame} / {N_STEPS}")
    for i, (x, y) in enumerate(walks):
        lines[i].set_data(x[:frame + 1], y[:frame + 1])
        head_dots[i].set_data([x[frame]], [y[frame]])
        dist = np.sqrt(x[frame]**2 + y[frame]**2)
        dist_texts[i].set_text(f"Walk {i+1}  |  dist from origin: {dist:.1f}")

ani = animation.FuncAnimation(
    fig, update,
    frames=N_STEPS + 1,
    init_func=init,
    interval=1000 / FPS,
    blit=False
)

print(f"Rendering -> {GIF_NAME} ...")
ani.save(GIF_NAME, writer="pillow", fps=FPS, dpi=120)
print(f"Saved: {GIF_NAME}")
plt.close(fig)