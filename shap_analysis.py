from common import *
import shap, matplotlib.pyplot as plt

model = TCN(len(ENV)); model.load_state_dict(torch.load("tcn_f6.pt")); model.eval()
class Wrap(nn.Module):                      # SHAP wants output shape (N, 1)
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(x).unsqueeze(1)

Xn, _, inorm = windows(tr | va)             # "normal conditions" only
rng = np.random.default_rng(0)
bg = Xn[rng.choice(len(Xn), 200, replace=False)]
pick = rng.choice(len(Xn), 600, replace=False)
Xs = Xn[pick]

explainer = shap.GradientExplainer(Wrap(model), bg)
sv = np.array(explainer.shap_values(Xs)).reshape(len(Xs), len(ENV), L) * y_sd  # in Hz

# 1) importance per channel (summed over the 48 h window)
per_ch = np.abs(sv.sum(axis=2)).mean(axis=0)
order = np.argsort(per_ch)[::-1]
print("Mean |SHAP| per channel [Hz]:")
for i in order: print(f"  {ENV[i]:8s} {per_ch[i]:.5f}")

# 2) importance per lag (how far back the model looks)
per_lag = np.abs(sv).mean(axis=0)[:, ::-1]  # column 0 = current hour

# 3) dependence: total SHAP of bridge temperature vs its current value
iT = ENV.index("tBD31A")
T_now = Xs[:, iT, -1].numpy() * sd["tBD31A"] + mu["tBD31A"]

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ax[0].barh([ENV[i] for i in order][::-1], per_ch[order][::-1])
ax[0].set_xlabel("mean |SHAP| [Hz]"); ax[0].set_title("Channel importance")
im = ax[1].imshow(per_lag[order], aspect="auto", cmap="viridis")
ax[1].set_yticks(range(len(ENV))); ax[1].set_yticklabels([ENV[i] for i in order])
ax[1].set_xlabel("hours ago"); ax[1].set_title("Importance vs lag"); fig.colorbar(im, ax=ax[1])
ax[2].scatter(T_now, sv[:, iT, :].sum(axis=1), s=4)
ax[2].axvline(0, color="gray", lw=.8)
ax[2].set_xlabel("tBD31A now [°C]"); ax[2].set_ylabel("SHAP of tBD31A [Hz]")
ax[2].set_title("Temperature effect (non-linear?)")
fig.tight_layout(); fig.savefig("fig4_shap.png", dpi=120)
print("Saved fig4_shap.png")