"""Labo : Transformer à deux branches (O/U, BTTS), testé sur 2025-2026."""
from collections import defaultdict, deque
import numpy as np, torch, torch.nn as nn
from model import charger

torch.manual_seed(42)
df = charger(); df = df[df.FTHG.notna()]
hist, last = defaultdict(lambda: deque(maxlen=10)), {}
S, Y, saison = [], [], []
def seq(e):
    v = list(hist[e])
    return [[0.0] * 6] * (10 - len(v)) + v
for r in df.itertuples():
    h, a = r.HomeTeam, r.AwayTeam
    S.append([seq(h), seq(a)])
    Y.append([float(r.FTHG + r.FTAG > 2.5), float(r.FTHG > 0 and r.FTAG > 0)]); saison.append(r.saison)
    for e, bp, bc, tp, tc, dom in ((h, r.FTHG, r.FTAG, r.HST, r.AST, 1), (a, r.FTAG, r.FTHG, r.AST, r.HST, 0)):
        repos = min((r.Date - last.get(e, r.Date)).days, 30)
        hist[e].append(np.nan_to_num([bp / 3, bc / 3, tp / 6, tc / 6, dom, repos / 30]).tolist()); last[e] = r.Date
S, Y, saison = torch.tensor(S, dtype=torch.float32), torch.tensor(Y), np.array(saison)

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Linear(6, 32); s.pos = nn.Parameter(torch.zeros(10, 32))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, 0.3, batch_first=True), 1)
        s.tete = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))
    def forward(s, x):
        z = [s.enc(s.emb(x[:, i]) + s.pos).mean(1) for i in (0, 1)]
        return s.tete(torch.cat(z, 1))

tr = np.where(~np.isin(saison, ["1819", "2425", "2526", "2627"]))[0]
va, te = np.where(saison == "2425")[0], np.where(saison == "2526")[0]
net, perte = Net(), nn.BCEWithLogitsLoss()
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
best, etat, patience = 9e9, None, 0
for epoque in range(40):
    net.train()
    for lot in torch.tensor(np.random.default_rng(epoque).permutation(tr)).split(256):
        opt.zero_grad(); perte(net(S[lot]), Y[lot]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        v = perte(net(S[va]), Y[va]).item()
    if v < best:
        best, etat, patience = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
    else:
        patience += 1
        if patience == 5:
            break
net.load_state_dict(etat); net.eval()
with torch.no_grad():
    z = net(S[te])
for i, nom in enumerate(["over", "btts"]):
    print(nom, "logloss_2526 =", round(perte(z[:, i], Y[te, i]).item(), 4))
