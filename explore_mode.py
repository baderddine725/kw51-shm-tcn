import pandas as pd, numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/kw51.csv", parse_dates=["time"])
MODE, T = "f6", "tBD31A"
before = df[df.time < "2019-05-15"]
after  = df[df.time > "2019-09-27"]

# 1) Which environmental variables move with f6? (Spearman, before retrofit)
env = ["tBD31A","rhBD31A","tVL","rhVL","vpVL","grVL","drVL","dnrVL","raVL","wsVL","wdVL"]
print("Spearman correlation with", MODE, "(before retrofit):")
print(before[env + [MODE]].corr(method="spearman")[MODE].drop(MODE)
      .sort_values(key=abs, ascending=False).round(2).to_string())

# 2) Linear baseline f6 = a*T + b, fitted on T > 0 only (before retrofit)
fit = before.dropna(subset=[MODE, T]).query(f"{T} > 0")
a, b = np.polyfit(fit[T], fit[MODE], 1)
print(f"\nLinear fit (T>0): f6 = {a:.5f}*T + {b:.4f}  ->  {a/b*100:.3f} %/°C")

for name, d in [("before", before), ("after", after)]:
    d = d.dropna(subset=[MODE, T])
    r = d[MODE] - (a*d[T] + b)
    print(f"Residual {name:6s}: mean = {r.mean():+.4f} Hz, std = {r.std():.4f} Hz")

# 3) Scatter f6 vs temperature, before vs after
plt.figure(figsize=(8, 5))
plt.scatter(before[T], before[MODE], s=2, alpha=.4, label="before retrofit")
plt.scatter(after[T],  after[MODE],  s=2, alpha=.4, label="after retrofit")
x = np.linspace(-10, 35, 100)
plt.plot(x, a*x + b, "k--", label="linear fit (T>0, before)")
plt.axvline(0, color="gray", lw=.8)
plt.xlabel(f"{T} [°C]"); plt.ylabel(f"{MODE} [Hz]"); plt.legend()
plt.title("KW51 mode 6: frequency vs bridge temperature")
plt.tight_layout(); plt.savefig("fig2_f6_vs_temperature.png", dpi=120)
print("\nSaved fig2_f6_vs_temperature.png")