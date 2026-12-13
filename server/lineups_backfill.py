#!/usr/bin/env python3
"""Download past lineups from API-Football for League One, League Two and
the National League. Runs on the droplet; uses only the Python standard library.

    python3 lineups_backfill.py            # everything from 2019/20 to now
    python3 lineups_backfill.py --report   # just show what's been downloaded

Your API key is read from ~/.apifootball_key (create it once, see below) or
asked for if that file doesn't exist. It is never printed or saved elsewhere.

    read -s -p "API-Football key: " K; echo "$K" > ~/.apifootball_key; chmod 600 ~/.apifootball_key; unset K

What it saves (in ~/football-lineups, or LINEUPS_DIR):
    fixtures/<league>_<season>.json      the season's fixture list
    matches/<league>_<season>/<id>.json.gz   one file per finished match:
        lineups (starting XI, bench, formation, coach), events (goals,
        cards, substitutions with minutes) and, where available, per-player
        minutes and stats.

It fetches 20 matches per request, so the whole 2019-2026 history is roughly
700 requests. It saves as it goes: stop it any time (Ctrl+C) and run it again
to carry on. It stops by itself before the daily request allowance runs out
and slows down if API-Football says the per-minute limit is near.
"""
import argparse
import getpass
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = os.environ.get("APIFOOTBALL_URL", "https://v3.football.api-sports.io")
LEAGUES = {41: "League One", 42: "League Two", 43: "National League"}
FIRST_SEASON = 2019
FINISHED = {"FT", "AET", "PEN", "AWD", "WO"}
BATCH = 20                 # API-Football allows up to 20 fixture ids per request
KEEP_SPARE = 20            # leave this many of the day's requests unused

DIR = Path(os.environ.get("LINEUPS_DIR", Path.home() / "football-lineups"))


class OutOfRequests(Exception):
    pass


class Api:
    def __init__(self, key: str):
        self.key = key
        self.used = 0
        self.day_left = None

    def get(self, path: str, **params):
        if self.day_left is not None and self.day_left <= KEEP_SPARE:
            raise OutOfRequests()
        url = f"{API}{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"x-apisports-key": self.key,
                                                   "User-Agent": "football-formintel-lineups"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    h = {k.lower(): v for k, v in r.headers.items()}
                    body = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:                       # too many per minute
                    time.sleep(30 * (attempt + 1))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError):
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"giving up on {path} after 5 tries")
        self.used += 1
        try:
            self.day_left = int(h.get("x-ratelimit-requests-remaining"))
        except (TypeError, ValueError):
            pass
        try:                                            # per-minute allowance
            if int(h.get("x-ratelimit-remaining", "99")) <= 1:
                time.sleep(61)
        except ValueError:
            pass
        errs = body.get("errors")
        if errs:
            msg = json.dumps(errs)
            if "request" in msg.lower() and "limit" in msg.lower():
                raise OutOfRequests()
            raise RuntimeError(f"API-Football said: {msg}")
        return body.get("response", [])


def read_key() -> str:
    f = Path.home() / ".apifootball_key"
    if f.exists():
        k = f.read_text().strip()
        if k:
            return k
    return getpass.getpass("API-Football key (not shown): ").strip()


def season_fixtures(api: Api, league: int, season: int, current: bool) -> list:
    f = DIR / "fixtures" / f"{league}_{season}.json"
    if f.exists() and not current:                      # finished seasons never change
        return json.loads(f.read_text())
    resp = api.get("/fixtures", league=league, season=season)
    rows = [{"id": x["fixture"]["id"], "date": x["fixture"]["date"],
             "status": x["fixture"]["status"]["short"],
             "home": x["teams"]["home"]["name"], "away": x["teams"]["away"]["name"],
             "round": x["league"].get("round")} for x in resp]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rows))
    return rows


def match_dir(league: int, season: int) -> Path:
    return DIR / "matches" / f"{league}_{season}"


def save_match(league: int, season: int, m: dict):
    d = match_dir(league, season)
    d.mkdir(parents=True, exist_ok=True)
    keep = {k: m.get(k) for k in ("fixture", "league", "teams", "goals", "score",
                                  "events", "lineups", "players")}
    tmp = d / f"{m['fixture']['id']}.tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(keep, fh, separators=(",", ":"))
    tmp.replace(d / f"{m['fixture']['id']}.json.gz")


def have(league: int, season: int) -> set:
    d = match_dir(league, season)
    return {int(p.name.split(".")[0]) for p in d.glob("*.json.gz")} if d.exists() else set()


def report():
    print(f"\nSaved in {DIR}")
    tot = full_tot = 0
    for league, name in LEAGUES.items():
        print(f"\n{name}")
        for f in sorted((DIR / "fixtures").glob(f"{league}_*.json")):
            season = int(f.stem.split("_")[1])
            fx = [x for x in json.loads(f.read_text()) if x["status"] in FINISHED]
            got, full = 0, 0
            for p in match_dir(league, season).glob("*.json.gz"):
                got += 1
                try:
                    with gzip.open(p, "rt", encoding="utf-8") as fh:
                        lu = json.load(fh).get("lineups") or []
                    if len(lu) == 2 and all(len(t.get("startXI") or []) == 11 for t in lu):
                        full += 1
                except (OSError, json.JSONDecodeError):
                    pass
            tot += got
            full_tot += full
            pct = f"{full / got:.0%}" if got else "-"
            print(f"  {season}/{str(season + 1)[2:]}: {len(fx):3d} finished, {got:3d} downloaded, "
                  f"{full:3d} with both starting XIs ({pct})")
    print(f"\nTotal: {tot} matches, {full_tot} with full lineups")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="only show what has been downloaded")
    ap.add_argument("--from", dest="first", type=int, default=FIRST_SEASON)
    a = ap.parse_args()
    if a.report:
        report()
        return

    api = Api(read_key())
    # which season is current, per league
    seasons = {}
    for league in LEAGUES:
        info = api.get("/leagues", id=league)
        seasons[league] = [(s["year"], bool(s.get("current"))) for s in info[0]["seasons"]
                           if s["year"] >= a.first]
    try:
        for league, name in LEAGUES.items():
            for season, current in sorted(seasons[league]):
                fx = season_fixtures(api, league, season, current)
                done = have(league, season)
                todo = [x["id"] for x in fx if x["status"] in FINISHED and x["id"] not in done]
                label = f"{name} {season}/{str(season + 1)[2:]}"
                if not todo:
                    print(f"{label}: all {len(done)} finished matches already saved")
                    continue
                print(f"{label}: {len(todo)} to fetch", flush=True)
                for i in range(0, len(todo), BATCH):
                    ids = todo[i:i + BATCH]
                    for m in api.get("/fixtures", ids="-".join(map(str, ids))):
                        save_match(league, season, m)
                    print(f"  {min(i + BATCH, len(todo))}/{len(todo)}"
                          f"  (requests left today: {api.day_left})", flush=True)
    except OutOfRequests:
        print(f"\nStopped: today's request allowance is nearly used up. Run it again tomorrow "
              f"and it will carry on where it left off.")
    except KeyboardInterrupt:
        print("\nStopped. Run it again to carry on.")
    finally:
        print(f"Requests used this run: {api.used}")
    report()


if __name__ == "__main__":
    main()
