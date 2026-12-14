"""News scorecard: did the betting market later move the way our tags said?

Value bets are rare, so judging news tags by paper bets alone would take
years. Instead every tagged MATCH is scored:

  shift = how far the tags moved our view of the match
  move  = how far the bookmakers' price moved between tagging and kick-off

Both are measured on "home win % minus away win %". If tags carry real
information the market hasn't priced, `move` follows `shift`:

  * moved our way  - share of tagged matches where the price moved in the
                     direction the tags predicted
  * capture        - how much of the predicted shift the market later made
                     (1.0 = all of it, 0 = none: already priced in or wrong,
                     below 0 = it moved the other way)

shift = how far the tags moved our view (our price vs the market price shown
when tagged). move = bookmakers' average pre-match price -> closing price
(Betfair's close where recorded). Early Betfair prices are not used as the
start: in these quiet markets they are too thin to be a fair baseline.
"""
import json

import numpy as np
import pandas as pd

from . import blend, config

NEWS_LOG = config.LOG_DIR / "news_log.csv"
NEWS_RUNS = config.DATA_DIR / "news_runs.csv"     # one row per run of the news task
KEY = ["date", "div", "home", "away"]


def _load() -> pd.DataFrame:
    if NEWS_LOG.exists():
        return pd.read_csv(NEWS_LOG)
    return pd.DataFrame(columns=KEY)


def record(preds: list[dict], run_ts: str):
    rows = []
    for p in preds:
        if not p["news"] or not p.get("prob_market"):
            continue
        m, f = p["prob_market"], p["prob"]
        rows.append({
            "date": p["date"], "time": p["time"], "div": p["div"],
            "home": p["home"], "away": p["away"], "tagged_at": run_ts,
            "mkt_h": m["h"], "mkt_d": m["d"], "mkt_a": m["a"],
            "our_h": f["h"], "our_d": f["d"], "our_a": f["a"],
            "tags": " | ".join(p["news"]), "status": "open",
            # Betfair at the time of tagging (sharper than the bookmaker snapshot)
            "bf_h": (p.get("betfair") or {}).get("now", [None] * 3)[0],
            "bf_a": (p.get("betfair") or {}).get("now", [None] * 3)[2],
        })
    if not rows:
        return
    allrows = pd.concat([_load(), pd.DataFrame(rows)], ignore_index=True)
    allrows = allrows.drop_duplicates(KEY, keep="first")
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    allrows.to_csv(NEWS_LOG, index=False)


def settle(results: pd.DataFrame, bf_index=None) -> pd.DataFrame:
    log = _load()
    if log.empty:
        return log
    for c in ("result", "close_h", "close_d", "close_a", "shift", "move", "measured_on"):
        if c not in log.columns:
            log[c] = np.nan
    log["result"] = log["result"].astype(object)
    log["measured_on"] = log["measured_on"].astype(object)
    done = results.dropna(subset=["hg", "ag"]).copy()
    done["date_s"] = done["date"].dt.strftime("%Y-%m-%d")
    done = done.drop_duplicates(["date_s", "div", "home", "away"]).set_index(
        ["date_s", "div", "home", "away"])
    today = pd.Timestamp.now().normalize()

    from . import betfair
    sup = lambda p: float(p[0]) - float(p[2])           # home% minus away%
    # Every row is (re)measured each run, so changes to the method apply to old tags too.
    for i, b in log[log["status"] != "void"].iterrows():
        key = (b["date"], b["div"], b["home"], b["away"])
        if key not in done.index:
            if b["status"] == "open" and pd.Timestamp(b["date"]) < today - pd.Timedelta(days=10):
                log.loc[i, "status"] = "void"
            continue
        m = done.loc[key]
        log.loc[i, "result"] = f"{int(m['hg'])}-{int(m['ag'])}"
        log.loc[i, "status"] = "settled"
        # Start: the bookmakers' average pre-match price (football-data collects it on
        # Friday afternoon / Tuesday, close to when tags are added). Early Betfair prices
        # in these quiet markets are too thin to measure from.
        start = blend.devig_rows([[m.get("avg_h"), m.get("avg_d"), m.get("avg_a")]])[0]
        # End: the closing price - Betfair's as recorded by the proxy, else football-data's.
        bf = bf_index.find(b["div"], b["date"], b["home"], b["away"]) if bf_index is not None else None
        close, src = betfair.close_probs(bf, "mo"), "betfair close"
        if not close:
            close, src = blend.devig_rows([[m.get("bfec_h"), m.get("bfec_d"), m.get("bfec_a")]])[0], "betfair close (file)"
            if not np.all(np.isfinite(close)):
                close, src = blend.devig_rows([[m.get("avgc_h"), m.get("avgc_d"), m.get("avgc_a")]])[0], "bookmaker close"
        close = np.array(close, float)
        if np.all(np.isfinite(start)) and np.all(np.isfinite(close)):
            log.loc[i, ["close_h", "close_d", "close_a"]] = np.round(close, 4)
            log.loc[i, "shift"] = round(sup([b["our_h"], 0, b["our_a"]]) - sup([b["mkt_h"], 0, b["mkt_a"]]), 4)
            log.loc[i, "move"] = round(sup(close) - sup(start), 4)
            log.loc[i, "measured_on"] = "bookmaker avg -> " + src
        else:
            log.loc[i, ["shift", "move"]] = np.nan
            log.loc[i, "measured_on"] = "no prices"
    log.to_csv(NEWS_LOG, index=False)
    return log


def write_summary(log: pd.DataFrame, run_ts: str):
    out = {"generated": run_ts, "tagged": 0, "settled": 0, "matches": [], "last_run": None}
    try:                                   # when did the news task last report in?
        runs = pd.read_csv(NEWS_RUNS)
        if len(runs):
            last = runs.iloc[-1]
            out["last_run"] = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                               for k, v in last.items()}
            out["runs"] = int(len(runs))
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError):
        pass
    if not log.empty:
        out["tagged"] = int(len(log))
        s = log[(log["status"] == "settled") & log.get("shift", pd.Series(dtype=float)).notna()]
        s = s[s["shift"].abs() >= 0.002]
        out["settled"] = int(len(s))
        if len(s):
            out["moved_our_way_pct"] = round(float((np.sign(s["move"]) == np.sign(s["shift"])).mean()), 3)
            out["capture"] = round(float((s["move"] * s["shift"]).sum() / (s["shift"] ** 2).sum()), 2)
            out["avg_shift_pts"] = round(float(s["shift"].abs().mean() * 100), 1)
        recent = log.sort_values(["date", "time"], ascending=False).head(60)
        cols = ["date", "home", "away", "tags", "status", "result", "shift", "move"]
        out["matches"] = json.loads(recent[[c for c in cols if c in recent.columns]].to_json(orient="records"))
    config.SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.SITE_DATA_DIR / "news.json").write_text(json.dumps(out, indent=1))
