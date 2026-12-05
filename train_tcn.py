from common import *
import matplotlib.pyplot as plt
# ---------- training ----------
Xtr, ytr, _ = windows(tr); Xva, yva, _ = windows(va)
print(f"Train windows: {len(Xtr)}   Val windows: {len(Xva)}")
model = TCN(len(ENV)); opt = torch.optim.Adam(model.parameters(), 1e-3)
best, patience = 1e9, 0
for ep in range(200):
    model.train(); perm = torch.randperm(len(Xtr))
    for b in range(0, len(Xtr), 128):
        j = perm[b:b+128]
        loss = nn.functional.mse_loss(model(Xtr[j]), ytr[j])
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): v = nn.functional.mse_loss(model(Xva), yva).item()
    if v < best:
        best, patience = v, 0
        state = {k: t.clone() for k, t in model.state_dict().items()}
    else: patience += 1
    if ep % 5 == 0: print(f"epoch {ep:3d}  train {loss.item():.4f}  val {v:.4f}")
    if patience >= 15: print(f"early stop at epoch {ep}"); break
model.load_state_dict(state); torch.save(state, "tcn_f6.pt")

# ---------- predict everywhere + linear baseline ----------
Xall, _, iall = windows(np.ones(len(df), bool))
model.eval()
with torch.no_grad(): p_tcn = model(Xall).numpy() * y_sd + y_mu
A = lambda Z: np.c_[Z[:, :, -1].numpy(), np.ones(len(Z))]
w = np.linalg.lstsq(A(Xtr), ytr.numpy(), rcond=None)[0]
p_lin = A(Xall) @ w * y_sd + y_mu

t = df.time.iloc[iall].reset_index(drop=True)
f = df[MODE].to_numpy()[iall]
res = {"TCN": f - p_tcn, "Linear": f - p_lin}

periods = {"train": (t < TRAIN_END), "val": (t >= TRAIN_END) & (t < VAL_END),
           "after": (t > RETRO_END)}
print("\n         | period | RMSE [Hz] | mean residual [Hz]")
for name, r in res.items():
    for pname, m in periods.items():
        rr = r[m.to_numpy()]
        print(f"{name:8s} | {pname:6s} | {np.sqrt(np.mean(rr**2)):.4f}    | {rr.mean():+.4f}")

# ---------- figure ----------
thr = 3 * res["TCN"][(periods["train"] | periods["val"]).to_numpy()].std()
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
ax[0].plot(t, f, ".", ms=1, label="measured f6")
ax[0].plot(t, p_tcn, ".", ms=1, label="TCN prediction")
ax[0].set_ylabel("f6 [Hz]"); ax[0].legend(markerscale=8)
ax[1].plot(t, res["Linear"], ".", ms=1, alpha=.4, label="residual linear")
ax[1].plot(t, res["TCN"], ".", ms=1, label="residual TCN")
ax[1].axhline(thr, color="r", ls="--", label="±3σ (train+val)"); ax[1].axhline(-thr, color="r", ls="--")
ax[1].set_ylabel("residual [Hz]"); ax[1].legend(markerscale=8)
for a in ax:
    a.axvspan(pd.Timestamp("2019-05-15"), pd.Timestamp(RETRO_END), color="orange", alpha=.15)
    a.axvline(pd.Timestamp(TRAIN_END), color="gray", lw=.8)
fig.suptitle("KW51 mode 6: environment-driven TCN and residual-based anomaly detection")
fig.tight_layout(); fig.savefig("fig3_tcn_residuals.png", dpi=120)
print(f"\n3σ threshold = {thr:.4f} Hz   ->   saved fig3_tcn_residuals.png")