"""
Question 6 – Buy Now vs Wait Strategy (Simplified)
When is waiting the better decision?

Output: q6_wait_simple.png – comparison of key thresholds
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────
SEED   = 42
N_PATHS = 800
HORIZON = 126
WAIT_DAYS = 21
S0 = 100.0
MU = 0.000953
SIGMA = 0.018420

np.random.seed(SEED)

# Simulate paths
t = np.arange(HORIZON + 1)
Z = np.random.normal(size=(HORIZON, N_PATHS))
inc = (MU - 0.5 * SIGMA**2) + SIGMA * Z
paths = S0 * np.exp(np.vstack([np.zeros(N_PATHS), np.cumsum(inc, axis=0)]))

# Buy-now strategy
terminal_now = paths[-1]
E_buy_now = terminal_now.mean()
P_gain_buy_now = np.mean(terminal_now >= S0)

# Wait strategy: evaluate at key thresholds
def eval_wait(paths, L, wait_days=WAIT_DAYS):
    """Returns (E[wealth], P(gain), P(entry triggered))"""
    N = paths.shape[1]
    wealth = np.zeros(N)
    for i in range(N):
        hits = np.where(paths[1:wait_days+1, i] <= L)[0]
        if len(hits) > 0:
            t_entry = hits[0] + 1
            entry_price = paths[t_entry, i]
            wealth[i] = (S0 / entry_price) * paths[-1, i]
        else:
            wealth[i] = S0
    return wealth.mean(), np.mean(wealth >= S0), np.mean(wealth < S0 + 1)

# Test key thresholds
thresholds = [92, 94, 96, 98]
results = []
for L in thresholds:
    E_wait, P_gain_wait, P_trig = eval_wait(paths, L)
    results.append({
        'L': L,
        'E_wait': E_wait,
        'E_diff': E_wait - E_buy_now,
        'P_gain_wait': P_gain_wait,
        'P_trig': P_trig,
    })

# ─────────────────────────────────────────────────────────────────
# Create comparison table figure
# ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5), facecolor='white')
ax.axis('tight')
ax.axis('off')

# Build table data
table_data = [
    ['Threshold\n$L$', 'E[wealth]\nwait', 'vs buy-now\n(difference)', 
     'P(gain)\nwait', 'P(entry\ntriggered)'],
    ['', f'${E_buy_now:.2f}$ (buy-now baseline)', '', 
     f'{P_gain_buy_now:.1%}', '—'],
]

for r in results:
    diff_str = f'${r["E_diff"]:+.2f}' if r['E_diff'] != 0 else '$0.00'
    better = '✓ Better' if r['E_diff'] > 0 else ''
    table_data.append([
        f'{r["L"]}',
        f'${r["E_wait"]:.2f}',
        f'{diff_str}' + (' ✓' if r['E_diff'] > 0 else ''),
        f'{r["P_gain_wait"]:.1%}',
        f'{r["P_trig"]:.1%}',
    ])

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.12, 0.18, 0.20, 0.18, 0.18])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2.5)

# Style header row
for i in range(5):
    table[(0, i)].set_facecolor('#1A56DB')
    table[(0, i)].set_text_props(weight='bold', color='white')
    table[(1, i)].set_facecolor('#E8F0FF')
    table[(1, i)].set_text_props(weight='bold')

# Alternate row colors
for i in range(2, len(table_data)):
    for j in range(5):
        if (i - 2) % 2 == 0:
            table[(i, j)].set_facecolor('#F8FAFC')
        else:
            table[(i, j)].set_facecolor('white')

plt.title('Question 6: When is Waiting Better?\n'
          f'Stock A, 126-day horizon, buy-now E[wealth] = ${E_buy_now:.2f}',
          fontsize=12, fontweight='bold', color='#111827', pad=20)

fig.savefig('q6_wait_simple.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('Saved: q6_wait_simple.png')

# Print summary
print(f"\nBuy now: E[wealth] = ${E_buy_now:.2f}, P(gain) = {P_gain_buy_now:.1%}")
print("\nWait strategy results:")
for r in results:
    status = "WORSE" if r['E_diff'] < 0 else "BETTER" if r['E_diff'] > 0 else "EQUAL"
    print(f"  L={r['L']}: E[wealth]=${r['E_wait']:.2f} (${r['E_diff']:+.2f}) — {status}")