import numpy as np
import matplotlib.pyplot as plt



T = 1.0       # Total time
N = 1000      # Number of steps
dt = T / N    # Time step size
M = 5         # Number of simulated paths
X0 = 10      # Initial starting value




mu_abm = 2    # Drift for ABM (absolute units)
sigma_abm = 3 # Volatility for ABM (absolute units)

mu_gbm = 0.02   # Drift for GBM (percentage)
sigma_gbm = 0.03 # Volatility for GBM (percentage)

# 1. Generate Wiener Process (W)
dW = np.random.normal(0, np.sqrt(dt), size=(M, N))
W = np.cumsum(dW, axis=1)
W = np.insert(W, 0, 0, axis=1) # Ensure W(0) = 0
t = np.linspace(0, T, N + 1)

# 2. Compute ABM paths: X(t) = X0 + mu*t + sigma*W(t)
paths_abm = X0 + mu_abm * t + sigma_abm * W

# 3. Compute GBM paths: S(t) = S0 * exp((mu - 0.5*sigma^2)*t + sigma*W(t))
exponent = (mu_gbm - 0.5 * sigma_gbm**2) * t + sigma_gbm * W
paths_gbm = X0 * np.exp(exponent)

# Plotting Comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

for i in range(M):
    ax1.plot(t, paths_abm[i], label=f"Path {i+1}")
    ax2.plot(t, paths_gbm[i], label=f"Path {i+1}")

ax1.set_title("Arithmetic Brownian Motion (ABM)\nAdditive: Can go negative")
ax1.axhline(0, color='black', lw=1, ls='--') # Zero threshold

ax2.set_title("Geometric Brownian Motion (GBM)\nMultiplicative: Stays positive")

plt.show()
