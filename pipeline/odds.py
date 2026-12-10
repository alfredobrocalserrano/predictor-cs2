"""Downloads upcoming CS2 fixtures and match-winner odds from OddsPapi into docs/odds.json.

Needs the ODDSPAPI_KEY environment variable (free key from oddspapi.io).
The free tier allows 250 requests a month, so each run makes one fixtures call
plus at most ODDS_MAX_CALLS odds calls (default 6), only for fixtures in the
next ODDS_WINDOW_HOURS hours (default 48) whose two teams the model knows.
Odds fetched in earlier runs are kept while the fixture is still upcoming.

API (v4): GET /fixtures?sportId=17&from=...&to=...  and  GET /odds?fixtureId=...
CS2 "Winner" market id is 171; outcome 171 = participant 1, 172 = participant 2.
"""
import datetime as dt
import difflib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://api.oddspapi.io/v4"
KEY = os.environ.get("ODDSPAPI_KEY", "").strip()
MAX_CALLS = int(os.environ.get("ODDS_MAX_CALLS", "6"))
WINDOW_H = int(os.environ.get("ODDS_WINDOW_HOURS", "48"))
OUT = "docs/odds.json"


def get(path, **params):
    params["apiKey"] = KEY
    url = f"{BASE}/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 429 and attempt < 2:
                time.sleep(3)
                continue
            raise
    return None


def norm(n):
    n = (n or "").lower()
    n = re.sub(r"\b(team|esports|e-sports|gaming|club|gg)\b", "", n)
    return re.sub(r"[^a-z0-9]", "", n)


def as_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, dict):
        for k in ("data", "fixtures", "items"):
            if isinstance(x.get(k), list):
                return x[k]
    return []


def winner_odds(board):
    out = {}
    for slug, bk in ((board or {}).get("bookmakerOdds") or {}).items():
        if slug == "demo" or slug.startswith("pinnacle+"):
            continue
        mk = ((bk or {}).get("markets") or {}).get("171") or {}
        oc = mk.get("outcomes") or {}
        prices = []
        for oid in ("171", "172"):
            pl = ((oc.get(oid) or {}).get("players") or {}).get("0") or {}
            prices.append(pl.get("price") if pl.get("active", True) else None)
        if all(isinstance(p, (int, float)) and p > 1 for p in prices):
            out[slug] = [round(float(prices[0]), 3), round(float(prices[1]), 3)]
    return out


def main():
    if not KEY:
        print("ODDSPAPI_KEY no está definida: no se descargan cuotas.")
        return 0
    teams = [t["name"] for t in json.load(open("docs/data.json"))["teams"]]
    by_norm = {norm(t): t for t in teams}

    def match(name):
        k = norm(name)
        if k in by_norm:
            return by_norm[k]
        close = difflib.get_close_matches(k, list(by_norm), n=1, cutoff=0.84)
        return by_norm[close[0]] if close else None

    now = dt.datetime.now(dt.timezone.utc)
    prev = {}
    if os.path.exists(OUT):
        try:
            prev = {f["id"]: f for f in json.load(open(OUT)).get("fixtures", [])}
        except (ValueError, KeyError):
            prev = {}

    raw = as_list(get("fixtures", sportId=17, **{"from": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                 "to": (now + dt.timedelta(days=3)).strftime("%Y-%m-%d")}))
    fixtures = []
    for f in raw:
        fid = str(f.get("fixtureId") or f.get("id") or "")
        start = f.get("startTime") or f.get("start") or ""
        if not fid or not start:
            continue
        n1, n2 = f.get("participant1Name", ""), f.get("participant2Name", "")
        fixtures.append({"id": fid, "start": start, "tournament": f.get("tournamentName", ""), "name1": n1, "name2": n2,
                         "team1": match(n1), "team2": match(n2), "hasOdds": bool(f.get("hasOdds", True)),
                         "odds": (prev.get(fid) or {}).get("odds", {})})

    def hours_to(f):
        try:
            return (dt.datetime.fromisoformat(f["start"].replace("Z", "+00:00")) - now).total_seconds() / 3600
        except ValueError:
            return 1e9

    todo = [f for f in fixtures if f["team1"] and f["team2"] and f["hasOdds"] and -1 <= hours_to(f) <= WINDOW_H]
    todo.sort(key=lambda f: (bool(f["odds"]), hours_to(f)))    # fixtures without odds yet go first
    calls = 0
    for f in todo[:MAX_CALLS]:
        o = winner_odds(get("odds", fixtureId=f["id"]))
        calls += 1
        if o:
            f["odds"] = o
        time.sleep(1.2)
    fixtures.sort(key=lambda f: f["start"])
    json.dump({"updated": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "source": "OddsPapi", "fixtures": fixtures},
              open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"{len(fixtures)} partidos, {sum(1 for f in fixtures if f['team1'] and f['team2'])} reconocidos, "
          f"{sum(1 for f in fixtures if f['odds'])} con cuotas; {calls + 1} peticiones usadas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
