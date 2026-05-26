import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


ticker = "^GSPC"
start_date = "2010-01-01"
data = yf.download(ticker, start=start_date)['Close'].squeeze()


log_returns = np.log(data / data.shift(1)).dropna()


daily_mean = log_returns.mean()
daily_std = log_returns.std()


sigma = (daily_std * np.sqrt(252)).item()
mu = ((daily_mean * 252) + (0.5 * sigma**2)).item()
S0 = data.iloc[-1].item() 

print(f"Estimated Annual Drift (mu): {mu:.4f}")
print(f"Estimated Annual Volatility (sigma): {sigma:.4f}")


T = 0.5                     # 6-month horizon
dt = 1/252                  # 1 trading day step
N = int(T / dt)             
n_paths = 100               

paths = np.zeros((N + 1, n_paths))
paths[0] = S0

# The drift term (mu - 0.5 * sigma^2) is constant, so we pre-calculate it
drift = (mu - 0.5 * sigma**2) * dt
vol = sigma * np.sqrt(dt)

for t in range(1, N + 1):
    Z = np.random.standard_normal(n_paths)
    # Using the discrete-time GBM formula:
    paths[t] = paths[t-1] * np.exp(drift + vol * Z)


plt.figure(figsize=(10, 6))
plt.plot(paths, linewidth=1, alpha=0.6)
plt.axhline(S0, color='red', linestyle='--', label=f'Starting Price: {S0:.2f}')
plt.title(f"S&P 500: {n_paths} Simulated GBM Paths (6-Month Horizon)")
plt.xlabel("Trading Days")
plt.ylabel("Price ($)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()