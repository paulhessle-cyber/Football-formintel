"""Which kind of 4/1+ bet loses least? Test for the "bet of the day".

For every match day since 2023/24, using only prices available before the
matches, build the best single, double, treble and fourfold paying at least
5.0 (4/1) at ONE UK bookmaker, then see what happened.

  chance    fair chance at pick time (average bookmaker price, margin removed)
  exp ROI   average return per 1 unit staked, judged by the CLOSING price
            (much less noisy than actual results, and not flattered by the pick)
  real ROI  what actually happened

Two ways of choosing:
  best chance  the most likely bet that still pays 4/1 or more
  best value   the highest chance x price that pays 4/1 or more (capped at 8/1)

Run:  python3 research/daily_bet_test.py          the rule the site uses (fp/daily.py), about 30 seconds
      python3 research/daily_bet_test.py --all    also compare singles, doubles, trebles and fourfolds
"""
import glob
import itertools
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fp import blend, config, daily, model  # noqa: E402
from fp.data import UK_BOOKS  # noqa: E402

TARGET, CAP = 5.0, 9.0
LOWER = ["E2", "E3", "EC"]
ALL5 = ["E0", "E1", "E2", "E3", "EC"]


def load():
    fr = []
    for f in sorted(glob.glob(str(ROOT / "data/raw/????_E*.csv"))):
        d = pd.read_csv(f, encoding="utf-8", on_bad_lines="skip").dropna(subset=["FTHG", "FTAG"]).copy()
        season, div = os.path.basename(f)[:-4].split("_")
        d["season"], d["lg"] = season, div
        d["d"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
        fr.append(d)
    D = pd.concat(fr, ignore_index=True)
    dv = lambda c: blend.devig_rows(D[c].to_numpy(float)) if all(x in D for x in c) else np.full((len(D), len(c)), np.nan)

    def first(*arrs):
        out = np.full(arrs[0].shape, np.nan)
        for a in arrs:
            need = np.isnan(out).any(1) & np.isfinite(a).all(1)
            out[need] = a[need]
        return out

    fair = np.column_stack([dv(["AvgH", "AvgD", "AvgA"]), dv(["Avg>2.5", "Avg<2.5"])])
    close = np.column_stack([
        first(dv(["BFECH", "BFECD", "BFECA"]), dv(["PSCH", "PSCD", "PSCA"]), dv(["AvgCH", "AvgCD", "AvgCA"])),
        first(dv(["BFEC>2.5", "BFEC<2.5"]), dv(["PC>2.5", "PC<2.5"]), dv(["AvgC>2.5", "AvgC<2.5"]))])
    hg, ag = D.FTHG.to_numpy(), D.FTAG.to_numpy()
    won = np.column_stack([hg > ag, hg == ag, hg < ag, hg + ag > 2.5, hg + ag < 2.5])
    suf = ["H", "D", "A", ">2.5", "<2.5"]
    price = {}
    for code, name in UK_BOOKS.items():
        p = np.column_stack([pd.to_numeric(D[code + s], errors="coerce").to_numpy(float) if code + s in D
                             else np.full(len(D), np.nan) for s in suf])
        for j, s in enumerate(suf):                    # same sanity check the site uses
            if "Max" + s in D:
                p[p[:, j] > D["Max" + s].to_numpy(float) * 1.011, j] = np.nan
        if np.isfinite(p).any():
            price[name] = p
    return D, fair, close, won, price


def combos(legs, k, how):
    """Best k-leg bet from legs = array [match, outcome, price, fair] at one bookmaker."""
    if len(legs) < k:
        return None
    if k > 1:                                          # keep the legs that lose least per price band
        v = legs[:, 2] * legs[:, 3]
        legs = legs[np.argsort(-v)][: {2: 220, 3: 70, 4: 34}[k]]
    n = len(legs)
    if n < k:
        return None
    idx = np.array(list(itertools.combinations(range(n), k))) if k > 1 else np.arange(n)[:, None]
    m = legs[idx, 0]
    ok = np.ones(len(idx), bool)
    for a, b in itertools.combinations(range(k), 2):
        ok &= m[:, a] != m[:, b]
    o = legs[idx, 2].prod(1)
    p = legs[idx, 3].prod(1)
    ok &= (o >= TARGET) & (o <= CAP)
    if not ok.any():
        return None
    s = np.where(ok, p if how == "chance" else p * o, -1)
    i = int(np.argmax(s))
    return idx[i], legs, o[i], p[i]


def run(D, fair, close, won, price, leagues, seasons, how, kinds, goals=True):
    use = D.lg.isin(leagues).to_numpy() & D.season.isin(seasons).to_numpy()
    out = {k: [] for k in kinds}
    for day, g in D[use].groupby("d"):
        ii = g.index.to_numpy()
        for k in kinds:
            best = None
            for book, P in price.items():
                rows = [(i, j, P[i, j], fair[i, j]) for i in ii for j in range(5 if goals else 3)
                        if np.isfinite(P[i, j]) and np.isfinite(fair[i, j]) and P[i, j] >= 1.2]
                if not rows:
                    continue
                r = combos(np.array(rows), k, how)
                if r is None:
                    continue
                idx, legs, o, p = r
                s = p if how == "chance" else p * o
                if best is None or s > best[0]:
                    L = legs[idx]
                    best = (s, o, p, L, book)
            if best:
                _, o, p, L, book = best
                mi, oi = L[:, 0].astype(int), L[:, 1].astype(int)
                c = close[mi, oi]
                out[k].append({"day": day, "odds": o, "chance": p, "close": np.prod(c) if np.isfinite(c).all() else np.nan,
                               "won": bool(won[mi, oi].all()), "book": book,
                               "ou": int((oi >= 3).sum()), "lgs": ",".join(D.lg.to_numpy()[mi]),
                               "out": ",".join("HDAOU"[x] for x in oi)})
    return {k: pd.DataFrame(v) for k, v in out.items()}


def line(label, r):
    if r.empty:
        print(f"{label:34s} none")
        return
    exp = (r.odds * r.close - 1).mean()
    roi = np.where(r.won, r.odds - 1, -1).mean()
    print(f"{label:34s} days={len(r):4d}  avg odds {r.odds.mean():4.2f}  chance {r.chance.mean():5.1%}"
          f"  won {r.won.mean():5.1%}  exp ROI {exp:+6.1%}  real ROI {roi:+6.1%} (±{r.odds.mean()*np.sqrt(r.won.mean()*(1-r.won.mean())/len(r)):.0%})")


def live_multi(D, fair, close, won, price):
    """The double/treble rule exactly as the site runs it (fp.daily.pick_multi)."""
    out = []
    use = D.lg.isin(LOWER)
    for day, g in D[use].groupby("d"):
        ii = g.index.to_numpy()
        ms = []
        for i in ii:
            p = {s: fair[i, j] for j, s in enumerate(daily.SELS) if np.isfinite(fair[i, j])}
            q = {b: {s: P[i, j] for j, s in enumerate(daily.SELS) if np.isfinite(P[i, j])} for b, P in price.items()}
            ms.append({"p": p, "prices": {b: v for b, v in q.items() if v}})
        if sum(bool(m["prices"]) for m in ms) < 2:
            continue
        b = daily.pick_multi(ms)
        if b:
            at = [(ii[l[0]], daily.SELS.index(l[1])) for l in b["legs"]]
            out.append({"season": D.season[ii[0]], "odds": b["odds"], "chance": b["chance"], "legs": len(at),
                        "close": np.prod([close[a] for a in at]), "won": all(won[a] for a in at), "book": b["book"]})
    return pd.DataFrame(out)


def live_same():
    """The one-match rule (fp.daily.pick_same) on every match in the backtest file."""
    bt = pd.read_csv(ROOT / "data/backtest_matches.csv", low_memory=False)
    bt = bt[bt[["b_h", "b_d", "b_a", "b_o25", "b_u25", "xg_h", "xg_a", "hg", "ag"]].notna().all(axis=1)]
    tm = model.TeamModel([], [], 0, {}, {}, {}, -0.05, None, {})
    n = bt.groupby("date")["home"].transform("size")
    out = []
    for r, only in zip(bt.itertuples(), n == 1):
        m = blend.fit_matrix(tm.score_matrix(r.xg_h, r.xg_a), (r.b_h, r.b_d, r.b_a), (r.b_o25, r.b_u25))
        c = daily.pick_same(m)
        out.append({"date": r.date, "only": only, "chance": c[2], "type": f"{c[0]}+{c[1]}",
                    "won": daily._won(c[0], int(r.hg), int(r.ag)) and daily._won(c[1], int(r.hg), int(r.ag))})
    return pd.DataFrame(out)


if __name__ == "__main__":
    D, fair, close, won, price = load()
    print(len(D), "matches;", {k: int(np.isfinite(v[:, 0]).sum()) for k, v in price.items()})
    print("\n== the site's double/treble rule")
    r = live_multi(D, fair, close, won, price)
    line("  all seasons", r)
    for s, g in r.groupby("season"):
        line(f"  {s}", g)
    run_ = best_ = 0
    for w in r.won:
        run_ = 0 if w else run_ + 1
        best_ = max(best_, run_)
    print(f"  doubles {(r.legs == 2).mean():.0%}, longest losing run {best_} days, returns {(1 + r.odds * r.close - 1).mean():.3f} per 1 staked")
    print("\n== the site's one-match rule (chance only: no price data exists)")
    q = live_same()
    for lab, g in (("every match", q), ("days with one match", q[q.only])):
        se = np.sqrt((g.chance * (1 - g.chance)).sum()) / len(g)
        print(f"  {lab:22s} n={len(g):4d}  chance {g.chance.mean():.1%}  won {g.won.mean():.1%} (±{se:.1%})  10th-90th pct chance {g.chance.quantile(.1):.1%}-{g.chance.quantile(.9):.1%}  draws {g.type.str.startswith('d').mean():.1%}")
    print("  picks:", q.type.value_counts(normalize=True).round(2).to_dict())
    if "--all" not in sys.argv:
        sys.exit()
    names = {1: "single", 2: "double", 3: "treble", 4: "fourfold"}
    for lab, lgs in (("League One/Two/National", LOWER), ("all five leagues", ALL5), ("PL + Championship only", ["E0", "E1"])):
        for how in ("chance", "value"):
            for slab, seas in (("all seasons", ["2324", "2425", "2526", "2627"]), ("last two", ["2526", "2627"])):
                print(f"\n== {lab} | pick by best {how} | {slab}")
                res = run(D, fair, close, won, price, lgs, seas, how, [1, 2, 3, 4])
                for k, r in res.items():
                    line("  " + names[k], r)
