import numpy as np, pandas as pd, scipy.io
import matplotlib.pyplot as plt

mat = scipy.io.loadmat("data/trackedmodes/trackedmodes.mat",
                       squeeze_me=True, struct_as_record=False)
m = mat["modes"]

# MATLAB datenum -> datetime (719529 = datenum of 1970-01-01)
time = pd.to_datetime(m.sdn - 719529, unit="D").round("min")

env_labels = [str(l).strip() for l in m.labels_env]
print("Environmental channels:")
for i, l in enumerate(env_labels):
    print(f"  {i:2d}  {l}")

df = pd.DataFrame({"time": time})
for k in range(14):
    df[f"f{k+1}"]  = m.f[:, k]
    df[f"xi{k+1}"] = m.xi[:, k]
for i, l in enumerate(env_labels):
    df[l] = m.env[:, i]
df.to_csv("data/kw51.csv", index=False)

print(f"\nPeriod: {df.time.min()}  ->  {df.time.max()}   ({len(df)} rows)")
print("\nMode | mean f [Hz] | missing %")
for k in range(14):
    f = df[f"f{k+1}"]
    print(f"{k+1:4d} | {f.mean():11.3f} | {f.isna().mean()*100:8.1f}")

fig, axes = plt.subplots(7, 2, figsize=(14, 16), sharex=True)
for k, ax in enumerate(axes.T.flat):
    ax.plot(df.time, df[f"f{k+1}"], ".", ms=1)
    ax.axvspan(pd.Timestamp("2019-05-15"), pd.Timestamp("2019-09-27"),
               color="orange", alpha=0.2)
    ax.set_ylabel(f"f{k+1} [Hz]")
fig.suptitle("KW51: tracked natural frequencies (orange = retrofit, approx.)")
fig.tight_layout()
fig.savefig("fig1_frequencies.png", dpi=120)
print("\nSaved fig1_frequencies.png")