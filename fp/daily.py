"""Bet of the day: one suggested bet per match day, paying 4/1 or bigger.

This is for interest, not an edge: the bookmakers' prices already contain
everything the model knows, so every bet here loses a little on average. The
rules below were chosen because, on past seasons, they give away the least
while still paying at least 4/1 (see research/daily_bet_test.py):

  multi   two or more matches with bookmaker prices: the double or treble at
          ONE UK bookmaker, paying 4/1 to 5/1, with the highest chance x price.
  same    one match, or no bookmaker prices by match day: a team to win plus a
          goals line (both teams to score, or over/under 2.5) in one match.
          No data feed carries prices for these, so the pick is the likeliest
          one a bookmaker should still price at 4/1 or bigger, and the advice
          is to take it only at that price.

The pick is made once per match day, at the first run where the bookmakers'
prices are in (or a few hours before the first kick-off if they never arrive),
and never changed after that. Every pick is logged in logs/daily_bets.json and
settled automatically. News tags are ignored here: they haven't shown an edge.
"""
import itertools
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import config, paper

FILE = config.LOG_DIR / "daily_bets.json"
UK = ZoneInfo("Europe/London")

SELS = ("h", "d", "a", "o25", "u25")
MIN_ODDS, MAX_ODDS = 5.0, 6.0     # combined odds of a double/treble: 4/1 to 5/1
MIN_LEG = 1.2                     # no legs shorter than 1/5
KEEP = {2: 220, 3: 70}            # legs considered per bookmaker, least margin first

# Same-match bets: checked against real "result & both teams to score" and
# "result & over/under 2.5" prices for five matches (Dec 2026). The bets this
# rule picks paid back 84-94p per 1, 88p on average, and all paid over 4/1.
# Draws were priced worst.
SAME_MAX, SAME_MIN = 0.165, 0.10
SAME_RETURN = 0.88

NOTICE = timedelta(minutes=20)    # ignore matches about to start
LOCK = timedelta(hours=6)         # no prices by now? pick without them
VOID_DAYS = 10


# ---------- choosing ----------

def pick_multi(matches: list[dict]) -> dict | None:
    """Best double or treble at one bookmaker.

    matches: [{"p": {selection: fair chance}, "prices": {bookmaker: {selection: price}}}]
    Returns {"book", "odds", "chance", "legs": [(match index, selection, price, chance)]}.
    """
    best = None
    for book in sorted({b for m in matches for b in m["prices"]}):
        legs = [(i, j, m["prices"][book][s], m["p"][s])
                for i, m in enumerate(matches) if book in m["prices"]
                for j, s in enumerate(SELS)
                if m["prices"][book].get(s, 0) >= MIN_LEG and m["p"].get(s)]
        if len(legs) < 2:
            continue
        legs = np.array(legs, float)
        legs = legs[np.argsort(-legs[:, 2] * legs[:, 3], kind="stable")]
        for k, keep in KEEP.items():
            use = legs[:keep]
            if len(use) < k:
                continue
            idx = np.array(list(itertools.combinations(range(len(use)), k)))
            match = use[idx, 0]
            ok = np.ones(len(idx), bool)
            for a, b in itertools.combinations(range(k), 2):
                ok &= match[:, a] != match[:, b]
            odds, chance = use[idx, 2].prod(axis=1), use[idx, 3].prod(axis=1)
            ok &= (odds >= MIN_ODDS - 1e-9) & (odds <= MAX_ODDS + 1e-9)
            if not ok.any():
                continue
            score = np.where(ok, odds * chance, -1.0)
            i = int(score.argmax())
            if best is None or score[i] > best["score"] + 1e-12:
                best = {"score": float(score[i]), "book": book,
                        "odds": float(odds[i]), "chance": float(chance[i]),
                        "legs": [(int(a), SELS[int(b)], float(o), float(p)) for a, b, o, p in use[idx[i]]]}
    return best


def same_match_chances(m: np.ndarray) -> dict:
    """Chance of each result + goals combination from a scoreline matrix."""
    g = np.arange(m.shape[0])
    h, a = g[:, None], g[None, :]
    result = {"h": h > a, "d": h == a, "a": h < a}
    both = (h > 0) & (a > 0)
    goals = {"btts": both, "nobtts": ~both, "o25": h + a > 2.5, "u25": h + a < 2.5}
    return {(r, x): float(m[rm & xm].sum()) for r, rm in result.items() for x, xm in goals.items()}


def pick_same(m: np.ndarray) -> tuple | None:
    """(result, goals, chance): likeliest one that should still pay 4/1+."""
    opts = {k: v for k, v in same_match_chances(m).items() if v <= SAME_MAX}
    wins = {k: v for k, v in opts.items() if k[0] != "d" and v >= SAME_MIN}
    pool = wins or opts                    # draws are priced worst: only if nothing else fits
    if not pool:
        return None
    (r, x), c = max(pool.items(), key=lambda kv: kv[1])
    return (r, x, c) if c > 0 else None


def kickoff(p: dict) -> datetime:
    try:
        t = datetime.fromisoformat(f"{p['date']}T{p.get('time') or '12:30'}")
    except ValueError:
        t = datetime.fromisoformat(f"{p['date']}T12:30")
    return t.replace(tzinfo=UK)


def label(sel: str, home: str, away: str) -> str:
    return {"h": f"{home} to win", "d": "Draw", "a": f"{away} to win",
            "o25": "Over 2.5 goals", "u25": "Under 2.5 goals",
            "btts": "Both teams to score", "nobtts": "Both teams NOT to score"}[sel]


def choose(day: list[dict], now: datetime) -> dict | None:
    """The bet for one match day, or None if it's too early (or too late).

    day: fixtures on one date, each with "_daily" = {"p", "prices", "m", "market"}.
    """
    left = [p for p in day if kickoff(p) > now + NOTICE]
    if not left:
        return None
    priced = [p for p in left if p["_daily"]["prices"]]

    def leg(p, sel, price=None, chance=None):
        out = {k: p[k] for k in ("div", "league", "date", "time", "home", "away")}
        out.update(sel=sel, label=label(sel, p["home"], p["away"]))
        if price is not None:
            out.update(price=round(price, 2), chance=round(chance, 4))
        return out

    if len(priced) >= 2:
        b = pick_multi([p["_daily"] for p in priced])
        if b:
            return {"kind": "multi", "book": b["book"], "odds": round(b["odds"], 2),
                    "chance": round(b["chance"], 4),
                    "legs": [leg(priced[i], s, o, c) for i, s, o, c in b["legs"]]}

    soon = min(kickoff(p) for p in left) - now <= LOCK
    if not (soon or len(priced) >= 2 or len(priced) == len(left)):
        return None                        # wait for the bookmakers' prices
    options = []
    for p in (priced or [q for q in left if q["_daily"]["market"]]):
        c = pick_same(p["_daily"]["m"])
        if c:
            options.append((p["div"] == "EC", -c[2], p, c))      # National League margins are widest
    if not options:
        return None
    _, _, p, (r, x, c) = min(options, key=lambda o: o[:2])
    return {"kind": "same", "book": None, "odds": MIN_ODDS, "chance": round(c, 4),
            "expect": round(max(MIN_ODDS, SAME_RETURN / c), 1),
            "legs": [leg(p, r), leg(p, x)]}


# ---------- the log ----------

def load() -> list[dict]:
    return json.loads(FILE.read_text()) if FILE.exists() else []      # a damaged file must fail, not be overwritten


def save(bets: list[dict]):
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(bets, indent=1))


def _by_day(preds: list[dict]) -> dict:
    days: dict[str, list] = {}
    for p in preds:
        days.setdefault(p["date"], []).append(p)
    return dict(sorted(days.items()))


def record(preds: list[dict], run_ts: str, now: datetime | None = None) -> list[dict]:
    """Add a bet for every match day that is ready and doesn't have one yet."""
    now = now or datetime.now(UK)
    bets = load()
    have = {b["date"] for b in bets}
    new = []
    for date, day in _by_day(preds).items():
        if date in have:
            continue
        b = choose(day, now)
        if b:
            new.append({"date": date, **b, "picked_at": run_ts, "version": config.VERSION, "status": "open"})
    if new:
        save(sorted(bets + new, key=lambda b: b["date"]))
    return new


# ---------- settling ----------

def _won(sel: str, hg: int, ag: int) -> bool:
    return {"h": hg > ag, "d": hg == ag, "a": hg < ag, "o25": hg + ag > 2.5, "u25": hg + ag < 2.5,
            "btts": hg > 0 and ag > 0, "nobtts": hg == 0 or ag == 0}[sel]


def _won_betfair(sel: str, rec: dict | None) -> bool | None:
    """Betfair settles the same night; the results file takes a day or two."""
    if not rec:
        return None
    if sel in ("h", "d", "a"):
        w = (rec.get("mo") or {}).get("won")
        return None if not w else w == sel
    if sel in ("o25", "u25"):
        w = (rec.get("ou") or {}).get("won")
        return None if not w else w == sel[0]
    return None


def settle(results: pd.DataFrame, bf_index=None, today: pd.Timestamp | None = None) -> list[dict]:
    bets = load()
    if not bets:
        return bets
    today = today if today is not None else pd.Timestamp.now().normalize()
    done: dict[tuple, list] = {}
    recent = results[results["date"] >= pd.Timestamp(bets[0]["date"]) - pd.Timedelta(days=1)]
    for _, r in recent.dropna(subset=["hg", "ag"]).iterrows():
        done.setdefault((r["div"], r["home"], r["away"]), []).append(r)

    for b in bets:
        old = (today - pd.Timestamp(b["date"])).days
        complete = b["status"] != "open" and all("score" in l or l.get("state") == "void" for l in b["legs"])
        if old < 0 or (complete and (b["kind"] == "same" or "close_ev" in b)) or (b["status"] != "open" and old > 14):
            continue
        closes = []
        for l in b["legs"]:
            day = pd.Timestamp(l["date"])
            row = next((r for r in done.get((l["div"], l["home"], l["away"]), [])
                        if 0 <= (r["date"] - day).days <= 2), None)
            bf = bf_index.find(l["div"], l["date"], l["home"], l["away"]) if bf_index is not None else None
            if row is not None:
                hg, ag = int(row["hg"]), int(row["ag"])
                l["score"] = f"{hg}-{ag}"
                l["state"] = "won" if _won(l["sel"], hg, ag) else "lost"
            elif not l.get("state"):
                w = _won_betfair(l["sel"], bf)
                if w is not None:
                    l["state"] = "won" if w else "lost"
                elif old > VOID_DAYS:
                    l["state"] = "void"            # postponed: the bookmaker drops the leg
            if b["kind"] == "multi" and l.get("state") in ("won", "lost"):
                closes.append(paper._close_prob(row if row is not None else pd.Series(dtype=float), l["sel"], None, bf))
        _finish(b)
        # what the bet was really worth, judged by the closing price of every leg
        if b["kind"] == "multi" and len(closes) == len(b["legs"]) and all(c is not None for c in closes):
            b["close_ev"] = round(float(b["odds"] * np.prod(closes) - 1), 4)
    save(bets)
    return bets


def _finish(b: dict):
    states = [l.get("state") for l in b["legs"]]
    if "lost" in states:
        b["status"], b["profit"] = "lost", -1.0
    elif None in states:
        b["status"] = "open"
        b.pop("profit", None)
    elif b["kind"] == "same":
        won = all(s == "won" for s in states)
        b["status"], b["profit"] = ("won", round(b["odds"] - 1, 2)) if won else ("void", 0.0)
    else:
        kept = [l["price"] for l in b["legs"] if l["state"] == "won"]
        odds = b["odds"] if len(kept) == len(states) else float(np.prod(kept)) if kept else 1.0
        b["status"], b["profit"] = ("won", round(odds - 1, 2)) if kept else ("void", 0.0)


# ---------- summary for the website ----------

def _stats(bets: list[dict]) -> dict:
    s = [b for b in bets if b["status"] in ("won", "lost")]
    out = {"bets": len(bets), "settled": len(s)}
    if s:
        ev = [b["close_ev"] for b in s if "close_ev" in b]
        out.update(won=sum(b["status"] == "won" for b in s),
                   expected=round(sum(b["chance"] for b in s), 1),
                   profit=round(sum(b["profit"] for b in s), 2),
                   close_ev=round(float(np.mean(ev)), 4) if ev else None)
    return out


def write_summary(bets: list[dict], preds: list[dict], run_ts: str, now: datetime | None = None):
    now = now or datetime.now(UK)
    today = now.strftime("%Y-%m-%d")
    have = {b["date"] for b in bets}
    waiting = [d for d, day in _by_day(preds).items()
               if d not in have and any(kickoff(p) > now + NOTICE for p in day)]
    out = {"generated": run_ts, "min_odds": MIN_ODDS,
           "picks": {b["date"]: b for b in bets if b["date"] >= today},
           "waiting": waiting,
           "stats": {"all": _stats(bets), "multi": _stats([b for b in bets if b["kind"] == "multi"]),
                     "same": _stats([b for b in bets if b["kind"] == "same"])},
           "history": sorted((b for b in bets if b["date"] < today or b["status"] != "open"),
                             key=lambda b: b["date"], reverse=True)[:120]}
    config.SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.SITE_DATA_DIR / "daily.json").write_text(json.dumps(out, indent=1))


def run(preds: list[dict], results: pd.DataFrame, bf_index, run_ts: str):
    record(preds, run_ts)
    write_summary(settle(results, bf_index), preds, run_ts)
