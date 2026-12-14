#!/usr/bin/env python3
"""Shrink the downloaded lineups to one small file and push it to your PRIVATE
GitHub repo (paulhessle-cyber/football-lineups), so the analysis can read it.

    python3 lineups_export.py

Needs (once): the private repo, and a deploy key on the droplet - see the
setup steps you were given. Uses only the Python standard library and git.

Output: lineups.jsonl.gz - one line per match:
  {"id", "lg", "season", "date", "home", "away", "hg", "ag",
   "teams": [{"id", "name", "coach", "formation",
              "xi":   [[player_id, name, pos], ...],
              "bench":[[player_id, name, pos], ...]}, home first],
   "subs":  [[minute, team_id, player_id, assist_id], ...],   # raw: which of the two
                                                               # went off is worked out later
   "reds":  [[minute, team_id, player_id], ...],
   "mins":  {player_id: minutes}  (League One/Two only)}
"""
import gzip
import json
import os
import subprocess
from pathlib import Path

SRC = Path(os.environ.get("LINEUPS_DIR", Path.home() / "football-lineups"))
REPO_DIR = Path.home() / "football-lineups-repo"
REPO = "git@github.com:paulhessle-cyber/football-lineups.git"
KEY = Path.home() / ".ssh" / "lineups_deploy"
LG = {41: "E2", 42: "E3", 43: "EC"}


def team_block(t):
    pl = lambda arr: [[(p.get("player") or {}).get("id"), (p.get("player") or {}).get("name"),
                       (p.get("player") or {}).get("pos")] for p in (arr or [])]
    return {"id": (t.get("team") or {}).get("id"), "name": (t.get("team") or {}).get("name"),
            "coach": (t.get("coach") or {}).get("id"), "formation": t.get("formation"),
            "xi": pl(t.get("startXI")), "bench": pl(t.get("substitutes"))}


def compact(m, league, season):
    fx, teams = m["fixture"], m.get("teams") or {}
    home_id = (teams.get("home") or {}).get("id")
    lu = sorted(m.get("lineups") or [], key=lambda t: (t.get("team") or {}).get("id") != home_id)
    out = {"id": fx["id"], "lg": LG[league], "season": season, "date": fx["date"],
           "home": (teams.get("home") or {}).get("name"), "away": (teams.get("away") or {}).get("name"),
           "hg": (m.get("goals") or {}).get("home"), "ag": (m.get("goals") or {}).get("away"),
           "teams": [team_block(t) for t in lu], "subs": [], "reds": []}
    for e in m.get("events") or []:
        t = e.get("time") or {}
        minute = (t.get("elapsed") or 0) + (t.get("extra") or 0)
        tid = (e.get("team") or {}).get("id")
        pid = (e.get("player") or {}).get("id")
        if (e.get("type") or "").lower() == "subst":
            out["subs"].append([minute, tid, pid, (e.get("assist") or {}).get("id")])
        elif (e.get("type") or "").lower() == "card" and "red" in (e.get("detail") or "").lower():
            out["reds"].append([minute, tid, pid])
    mins = {}
    for t in m.get("players") or []:
        for p in t.get("players") or []:
            st = (p.get("statistics") or [{}])[0] or {}
            mm = (st.get("games") or {}).get("minutes")
            if mm:
                mins[str((p.get("player") or {}).get("id"))] = mm
    if mins:
        out["mins"] = mins
    return out


def git(*args, cwd=None):
    env = dict(os.environ, GIT_SSH_COMMAND=f"ssh -i {KEY} -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new")
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True)


def main():
    rows = []
    for d in sorted((SRC / "matches").glob("*_*")):
        league, season = map(int, d.name.split("_"))
        for f in d.glob("*.json.gz"):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                rows.append(compact(json.load(fh), league, season))
    rows.sort(key=lambda r: (r["date"], r["id"]))
    print(f"{len(rows)} matches")

    if not KEY.exists():
        raise SystemExit(f"No deploy key at {KEY} - do the setup steps first.")
    if not (REPO_DIR / ".git").exists():
        git("clone", REPO, str(REPO_DIR))
    out = REPO_DIR / "lineups.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    git("add", "lineups.jsonl.gz", cwd=REPO_DIR)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO_DIR).returncode == 0:
        print("No changes since the last export.")
        return
    git("-c", "user.name=droplet", "-c", "user.email=droplet@localhost",
        "commit", "-m", f"Lineups export: {len(rows)} matches", cwd=REPO_DIR)
    git("push", "origin", "HEAD:main", cwd=REPO_DIR)
    print("Pushed to paulhessle-cyber/football-lineups (private).")


if __name__ == "__main__":
    main()
