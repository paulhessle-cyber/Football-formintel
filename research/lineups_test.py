"""Lineup research: do team sheets carry information the betting market doesn't?

Reads the private lineup export (football-lineups repo) and football-data odds
in data/raw. Run:  python3 research/lineups_test.py /path/to/lineups.jsonl.gz

Per team and match, from that team's PREVIOUS matches only:
  absence   share of the team's usual starters (decay-weighted starts) not in today's XI
  gk_change today's goalkeeper isn't the team's usual one
  new_coach first match under a coach not seen in the team's previous match
Tested against football-data's pre-match prices (collected before team news)
and closing prices (after team sheets).
"""
import difflib
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fp import blend  # noqa: E402

DECAY = 0.8          # weight of a start k matches ago = DECAY**k
LOOKBACK = 12


# ── lineup features ──────────────────────────────────────────────────────────
def features(rows):
    hist = defaultdict(list)                 # team id -> list of (xi ids, gk id, coach)
    out = []
    for r in sorted(rows, key=lambda r: (r["date"], r["id"])):
        if len(r["teams"]) != 2:
            continue
        rec = {"id": r["id"], "lg": r["lg"], "date": r["date"][:10], "home": r["home"], "away": r["away"]}
        for side, t in zip("ha", r["teams"]):
            xi = [p[0] for p in t["xi"]]
            gk = next((p[0] for p in t["xi"] if p[2] == "G"), None)
            h = hist[t["id"]][-LOOKBACK:]
            if len(h) >= 5:
                w = defaultdict(float)
                gkw = defaultdict(float)
                for k, (pxi, pgk, _) in enumerate(reversed(h)):
                    for p in pxi:
                        w[p] += DECAY ** k
                    if pgk:
                        gkw[pgk] += DECAY ** k
                top = sorted(w.items(), key=lambda x: -x[1])[:11]
                tot = sum(v for _, v in top)
                rec[side + "_abs"] = sum(v for p, v in top if p not in xi) / tot
                usual_gk = max(gkw.items(), key=lambda x: x[1])[0] if gkw else None
                rec[side + "_gk"] = float(gk is not None and usual_gk is not None and gk != usual_gk)
                rec[side + "_coach"] = float(t["coach"] is not None and h[-1][2] is not None and t["coach"] != h[-1][2])
            hist[t["id"]].append((xi, gk, t["coach"]))
        out.append(rec)
    return pd.DataFrame(out)


# ── join with football-data ──────────────────────────────────────────────────
def norm(s):
    s = str(s).lower().replace("&", "and")
    s = re.sub(r"\b(fc|afc|town|city|united|utd|county|rovers|athletic|wanderers|stanley|albion|harriers|moors|borough)\b", " ", s)
    return re.sub(r"[^a-z]", "", s)


def sim(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b or a.startswith(b) or b.startswith(a):
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def odds():
    fr = []
    for f in sorted((ROOT / "data/raw").glob("*_E[23C].csv")):
        d = pd.read_csv(f, encoding="utf-8", on_bad_lines="skip")
        d = d.dropna(subset=["FTHG"])
        d["lg"] = f.stem.split("_")[1]
        d["d"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed").dt.strftime("%Y-%m-%d")
        fr.append(d)
    return pd.concat(fr, ignore_index=True)


def join(feat, fd):
    by = defaultdict(list)
    for i, r in feat.iterrows():
        by[(r["lg"], r["date"])].append(i)
    rows = []
    for _, m in fd.iterrows():
        best, sc = None, 0
        for dd in (m["d"], (pd.Timestamp(m["d"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                   (pd.Timestamp(m["d"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")):
            for i in by.get((m["lg"], dd), []):
                s = min(sim(feat.at[i, "home"], m["HomeTeam"]), sim(feat.at[i, "away"], m["AwayTeam"]))
                if s > sc:
                    best, sc = i, s
        if best is not None and sc >= 0.7:
            rows.append({**m.to_dict(), **feat.loc[best].add_prefix("f_").to_dict()})
    return pd.DataFrame(rows)


# ── tests ────────────────────────────────────────────────────────────────────
def probs(df, cols):
    return blend.devig_rows(df[cols].to_numpy(float))


def shift(p, x, b):
    """Move probability from away to home by exp(b*x) on the home/away odds."""
    q = p * np.column_stack([np.exp(b * x / 2), np.ones(len(x)), np.exp(-b * x / 2)])
    return q / q.sum(1, keepdims=True)


def ll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()


def main(path):
    rows = [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8")]
    feat = features(rows)
    fd = odds()
    J = join(feat, fd)
    J = J.dropna(subset=["f_h_abs", "f_a_abs"])
    print(f"lineup matches {len(feat)}, odds matches {len(fd)}, joined with history {len(J)}")

    y = np.select([J.FTHG > J.FTAG, J.FTHG == J.FTAG], [0, 1], 2)
    op = probs(J, ["AvgH", "AvgD", "AvgA"])
    cl = probs(J, ["AvgCH", "AvgCD", "AvgCA"])
    ok = np.isfinite(op).all(1) & np.isfinite(cl).all(1)
    J, y, op, cl = J[ok].reset_index(drop=True), y[ok], op[ok], cl[ok]
    sup = lambda p: p[:, 0] - p[:, 2]
    move = sup(cl) - sup(op)

    J["x_abs"] = J.f_a_abs - J.f_h_abs            # positive = away more weakened = good for home
    J["x_gk"] = J.f_a_gk - J.f_h_gk
    J["x_coach"] = J.f_h_coach - J.f_a_coach
    print("\nHow often:", f"avg share of usual XI missing {J[['f_h_abs','f_a_abs']].stack().mean():.0%},",
          f"GK change {J[['f_h_gk','f_a_gk']].stack().mean():.0%}, new coach {J[['f_h_coach','f_a_coach']].stack().mean():.1%}")

    print("\n1) Does the market move with team sheets? (pre-match price -> close, home% minus away%)")
    X = np.column_stack([J.x_abs, J.x_gk, J.x_coach, np.ones(len(J))])
    coef, res, *_ = np.linalg.lstsq(X, move, rcond=None)
    r2 = 1 - ((move - X @ coef) ** 2).sum() / ((move - move.mean()) ** 2).sum()
    print(f"   move (pts) = {coef[0]*100:+.1f} x missing-share diff {coef[1]*100:+.1f} x GK change diff "
          f"{coef[2]*100:+.1f} x new coach   R2 = {r2:.3f}   (avg |move| {np.abs(move).mean()*100:.1f} pts)")
    for q in [(0.3, 1)]:
        big = np.abs(J.x_abs) >= q[0]
        print(f"   matches where one side is missing 30%+ more of its usual XI: n={big.sum()}, "
              f"avg move towards the stronger XI {np.mean(np.sign(J.x_abs[big]) * move[big])*100:+.1f} pts")

    seasons = J["f_date"].str[:4].astype(int) + (J["f_date"].str[5:7].astype(int) >= 7)
    train = (seasons <= 2025).to_numpy()          # seasons starting 2023, 2024
    test = ~train
    print(f"\n   train {train.sum()} matches (2023/24-2024/25), test {test.sum()} (2025/26-2026/27)")

    def fitb(base, x, m):
        return minimize_scalar(lambda b: ll(shift(base[m], x[m], b), y[m]), bounds=(-5, 5), method="bounded").x

    print("\n2) Pre-match price + team sheets vs the closing price (outcome log loss, lower is better)")
    x = (J.x_abs + 0.5 * J.x_gk).to_numpy()
    b = fitb(op, x, train)
    for name, m in (("train", train), ("TEST", test)):
        print(f"   {name}: pre-match {ll(op[m], y[m]):.4f}   pre-match + team sheets {ll(shift(op[m], x[m], b), y[m]):.4f}"
              f"   close {ll(cl[m], y[m]):.4f}   (b={b:.2f})")
    print("\n3) Does the CLOSING price under-react to team sheets? (edge test)")
    b2 = fitb(cl, x, train)
    for name, m in (("train", train), ("TEST", test)):
        print(f"   {name}: close {ll(cl[m], y[m]):.4f}   close + team sheets {ll(shift(cl[m], x[m], b2), y[m]):.4f}   (b={b2:.2f})")
    by_lg = J.groupby("lg").apply(lambda g: np.mean(np.abs(move[g.index])) * 100)
    print("\n   avg pre-match->close move by league (pts):", by_lg.round(1).to_dict())
    J.assign(move=move).to_pickle(ROOT / "research" / "lineups_joined.pkl")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/football-lineups/lineups.jsonl.gz")
