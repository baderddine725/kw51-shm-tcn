import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
torch.manual_seed(0); np.random.seed(0)

MODE, L = "f6", 48
ENV = ["tBD31A","rhBD31A","tVL","rhVL","vpVL","grVL","drVL","dnrVL","raVL","wsVL"]
TRAIN_END, VAL_END, RETRO_END = "2019-04-15", "2019-05-15", "2019-09-27"

# ---------- data ----------
df = pd.read_csv("data/kw51.csv", parse_dates=["time"])
print("Missing env %:", (df[ENV].isna().mean()*100).round(1).to_dict())
df[ENV] = df[ENV].interpolate(limit_direction="both")

tr = (df.time < TRAIN_END).to_numpy()
va = ((df.time >= TRAIN_END) & (df.time < VAL_END)).to_numpy()
mu, sd = df.loc[tr, ENV].mean(), df.loc[tr, ENV].std()
X = ((df[ENV] - mu) / sd).to_numpy(np.float32)
y_mu, y_sd = df.loc[tr, MODE].mean(), df.loc[tr, MODE].std()
y = ((df[MODE] - y_mu) / y_sd).to_numpy(np.float32)

ends = np.arange(L - 1, len(df))                 # last index of each window
def windows(sel):
    i = ends[sel[ends] & ~np.isnan(y[ends])]
    Xw = np.stack([X[j-L+1:j+1] for j in i])     # (N, L, C)
    return torch.tensor(Xw).transpose(1, 2), torch.tensor(y[i]), i

# ---------- model ----------
class Block(nn.Module):
    def __init__(s, cin, cout, d, k=3, p=0.1):
        super().__init__()
        s.pad = (k - 1) * d
        s.c1 = nn.Conv1d(cin, cout, k, dilation=d)
        s.c2 = nn.Conv1d(cout, cout, k, dilation=d)
        s.act, s.drop = nn.ReLU(), nn.Dropout(p)
        s.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x):                            # left padding = causal
        h = s.drop(s.act(s.c1(nn.functional.pad(x, (s.pad, 0)))))
        h = s.drop(s.act(s.c2(nn.functional.pad(h, (s.pad, 0)))))
        return s.act(h + s.skip(x))

class TCN(nn.Module):
    def __init__(s, cin, ch=32, dil=(1, 2, 4, 8)):
        super().__init__()
        blocks, c = [], cin
        for d in dil: blocks.append(Block(c, ch, d)); c = ch
        s.net, s.head = nn.Sequential(*blocks), nn.Linear(ch, 1)
    def forward(s, x): return s.head(s.net(x)[:, :, -1]).squeeze(-1)
