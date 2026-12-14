"""Player ratings from lineups, then the same tests with quality-weighted team sheets.

Rating: ridge regression of each match's goal difference on who started
(+1 home XI, -1 away XI) plus home advantage, older matches down-weighted.
Refitted at the start of every month on earlier matches only. A team's lineup
strength = average rating of today's XI minus that of its usual XI.
"""
import gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import lsqr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lineups_test as T

HALF_LIFE_DAYS = 365
RIDGE = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0

def run(path):
    rows = [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8")]
    rows = [r for r in rows if len(r["teams"]) == 2 and r["hg"] is not None]
    rows.sort(key=lambda r: (r["date"], r["id"]))
    dates = pd.to_datetime([r["date"][:10] for r in rows])
    pid = {}
    for r in rows:
        for t in r["teams"]:
            for p in t["xi"]:
                pid.setdefault(p[0], len(pid))
    n = len(pid)
    I, J, V = [], [], []
    for i, r in enumerate(rows):
        for s, t in zip((1, -1), r["teams"]):
            for p in t["xi"]:
                I.append(i); J.append(pid[p[0]]); V.append(s)
    X = csr_matrix((V, (I, J)), shape=(len(rows), n))
    gd = np.array([r["hg"] - r["ag"] for r in rows], float)
    months = pd.date_range("2021-07-01", dates.max() + pd.offsets.MonthBegin(1), freq="MS")
    beta_at = {}
    for m in months:
        tr = np.where(dates < m)[0]
        if len(tr) < 1000: continue
        w = 0.5 ** ((m - dates[tr]).days.to_numpy() / HALF_LIFE_DAYS)
        sw = np.sqrt(w)
        A = diags(sw) @ X[tr]
        yy = sw * (gd[tr] - np.average(gd[tr], weights=w))      # home advantage removed
        beta_at[m] = lsqr(A, yy, damp=np.sqrt(RIDGE))[0]
    # lineup strength per match: today's XI vs usual XI
    hist = defaultdict(list)
    feat = []
    for i, r in enumerate(rows):
        m = dates[i].to_period("M").to_timestamp()
        beta = beta_at.get(m)
        rec = {"id": r["id"], "lg": r["lg"], "date": r["date"][:10], "home": r["home"], "away": r["away"]}
        for side, t in zip("ha", r["teams"]):
            xi = [pid[p[0]] for p in t["xi"]]
            h = hist[t["id"]][-12:]
            if beta is not None and len(h) >= 5:
                wts = defaultdict(float)
                for k, pxi in enumerate(reversed(h)):
                    for p in pxi: wts[p] += 0.8 ** k
                top = sorted(wts.items(), key=lambda x: -x[1])[:11]
                usual = sum(beta[p] * v for p, v in top) / sum(v for _, v in top) * 11
                today = sum(beta[p] for p in xi)
                rec[side + "_str"] = today - usual
                rec[side + "_lvl"] = today
                rec[side + "_abs"] = sum(v for p, v in top if p not in xi) / sum(v for _, v in top)
            hist[t["id"]].append(xi)
        feat.append(rec)
    return pd.DataFrame(feat)

def main(path):
    feat = run(path)
    fd = T.odds()
    J = T.join(feat, fd).dropna(subset=["f_h_str", "f_a_str"]).reset_index(drop=True)
    y = np.select([J.FTHG > J.FTAG, J.FTHG == J.FTAG], [0, 1], 2)
    op = T.probs(J, ["AvgH", "AvgD", "AvgA"]); cl = T.probs(J, ["AvgCH", "AvgCD", "AvgCA"])
    ok = np.isfinite(op).all(1) & np.isfinite(cl).all(1)
    J, y, op, cl = J[ok].reset_index(drop=True), y[ok], op[ok], cl[ok]
    move = (cl[:, 0] - cl[:, 2]) - (op[:, 0] - op[:, 2])
    x = (J.f_h_str - J.f_a_str).to_numpy()            # goals of lineup strength, home minus away
    lvl = (J.f_h_lvl - J.f_a_lvl).to_numpy()
    print(f"ridge {RIDGE}: matches {len(J)}   lineup-strength diff: sd {x.std():.2f} goals")
    c = np.polyfit(x, move, 1); r2 = np.corrcoef(x, move)[0, 1] ** 2
    print(f"1) pre-match -> close move = {c[0]*100:+.1f} pts per goal of lineup strength, R2 {r2:.3f}")
    big = np.abs(x) >= np.percentile(np.abs(x), 90)
    print(f"   top 10% lineup differences (n={big.sum()}): market moved {np.mean(np.sign(x[big])*move[big])*100:+.1f} pts towards the stronger XI")
    seasons = J["f_date"].str[:4].astype(int) + (J["f_date"].str[5:7].astype(int) >= 7)
    train = (seasons <= 2025).to_numpy(); test = ~train
    for label, base in (("pre-match", op), ("close", cl)):
        b = T.minimize_scalar(lambda b: T.ll(T.shift(base[train], x[train], b), y[train]), bounds=(-5, 5), method="bounded").x
        print(f"2/3) {label:9s} + lineup strength (b={b:+.2f}):  train {T.ll(base[train],y[train]):.4f} -> {T.ll(T.shift(base[train],x[train],b),y[train]):.4f}"
              f"   TEST {T.ll(base[test],y[test]):.4f} -> {T.ll(T.shift(base[test],x[test],b),y[test]):.4f}")
    print(f"   close alone TEST {T.ll(cl[test],y[test]):.4f}")
    # does the player-based team LEVEL beat the market? (overall strength, not just changes)
    b = T.minimize_scalar(lambda b: T.ll(T.shift(cl[train], lvl[train], b), y[train]), bounds=(-5, 5), method="bounded").x
    print(f"   close + full lineup level (b={b:+.2f}): TEST {T.ll(T.shift(cl[test],lvl[test],b),y[test]):.4f}")
    J.assign(x=x, lvl=lvl, move=move).to_pickle(Path(__file__).parent / "lineups_players.pkl")

if __name__ == "__main__":
    main(sys.argv[1])
