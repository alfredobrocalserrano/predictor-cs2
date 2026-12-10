"""Exports the compact JSON that powers the web page."""
import json
import os
import re
from collections import defaultdict
import numpy as np
import pandas as pd

RAW = os.environ.get("CS2_RAW", "data/raw")
HLTV = os.environ.get("CS2_HLTV", "data/hltv")

st = json.load(open("work/state.json"))
model = json.load(open("work/model.json"))
pl = json.load(open("work/players.json"))
mk = json.load(open("work/markets.json"))
mk["total"].pop("26.5", None)

df = pd.read_csv(f"{RAW}/cs2_all_tiers_games.csv", low_memory=False)
df["datetime"] = pd.to_datetime(df.datetime)
END = df.datetime.max()
series = df[(df.is_total == True) & df.score1_match.notna()].copy()
maps = df[(df.is_total == False) & df.map_name.notna() & df.score1_game.notna()].copy()

# ---- active map pool (last 90 days) ----
recent = maps[maps.datetime >= END - pd.Timedelta(days=45)]   # short window so a rotated-out map drops quickly
POOL = recent.map_name.value_counts().head(7).index.tolist()
POOL = sorted(POOL)

# ---- active teams ----
mp180 = maps[maps.datetime >= END - pd.Timedelta(days=180)]
cnt = pd.concat([mp180.team1, mp180.team2]).value_counts()
last_seen = {k: pd.Timestamp(v) for k, v in st["last_seen"].items()}
teams = [t for t, c in cnt.items() if c >= 8 and last_seen.get(t, END) >= END - pd.Timedelta(days=120)
         and t in st["last_lineup"]]
print("active teams:", len(teams), "| pool:", POOL, "| data end:", END)

# tier of each match
tiers = {}
for t in (1, 2, 3):
    for i in pd.read_csv(f"{RAW}/cs2_tier{t}_games.csv", usecols=["match_id"]).match_id.unique():
        tiers[i] = t


def exp_counts(team):
    out = defaultdict(int)
    for d, m in st["hist_maps"].get(team, []):
        if (END - pd.Timestamp(d)).days <= 180:
            out[m] += 1
    return out


# dataset name -> HLTV name, where normalising is not enough (checked by roster)
ALIASES = {"FaZe Clan": "FaZe", "1w Team": "1win", "FUT Esports": "FUT", "Sashi Esport": "Sashi",
           "Prestige Esport": "Prestige", "DENDELE CS": "DENDELE"}
NO_MATCH = {"Team Flacons"}   # not Team Falcons


def norm(n):
    n = n.lower()
    n = re.sub(r"\b(team|esports?|gaming|clan|club)\b", "", n)
    return re.sub(r"[^a-z0-9]", "", n)


def hkey(team):
    if team in NO_MATCH:
        return None
    return norm(ALIASES.get(team, team))


# HLTV snapshot (last 3 months) for CT/T and pick/ban
hl = pd.read_csv(f"{HLTV}/hltv_cs2_team_map_stats.csv")
hl = hl[hl.Timeframe == "Last 3 Months"]
# the scraper can keep an old map name after a pool change (e.g. Cache listed as Overpass)
played3 = hl.groupby("Map")["Times played"].sum()
missing = [m for m in POOL if played3.get(m, 0) == 0]
extra = [m for m, n in played3.items() if n > 0 and m not in POOL]
MAP_FIX = dict(zip(extra, missing)) if len(missing) == len(extra) == 1 else {}
if MAP_FIX:
    print("HLTV map name fix:", MAP_FIX)
hl = hl.assign(Map=hl.Map.replace(MAP_FIX))
hl_by = {norm(t): g for t, g in hl.groupby("Team")}
vr = pd.read_csv(f"{HLTV}/hltv_valve_rankings.csv")
vr["Date"] = pd.to_datetime(vr.Date)
vr_last = vr[vr.Date == vr.Date.max()]
vrs = {norm(r.Team): (int(r.Rank), int(r.Points)) for r in vr_last.itertuples()}
VRS_DATE = vr.Date.max().date().isoformat()


def pct(s):
    try:
        return round(float(str(s).strip("%")), 1)
    except ValueError:
        return None


# player country codes from the raw "nick (Name), CC" strings
COUNTRY = {}
for side in (1, 2):
    for i in range(1, 6):
        sub = df[[f"team{side}_player{i}_id", f"team{side}_player{i}"]].dropna()
        for pid, txt in zip(sub.iloc[:, 0], sub.iloc[:, 1]):
            mm = re.search(r",\s*([A-Z]{2})\s*$", str(txt))
            if mm:
                COUNTRY[int(pid)] = mm.group(1)

TEAMS = []
tidx = {}
for t in sorted(teams, key=lambda x: -st["team_elo"][x]):
    ids = st["last_lineup"][t]
    players = []
    for pid in ids:
        pp = pl["players"].get(str(pid))
        if not pp:
            continue
        players.append({"id": pid, "nick": pp["nick"], "cc": COUNTRY.get(int(pid), ""), "elo": round(st["player_elo"].get(str(pid), st["team_elo"][t] - 50), 1),
                        "n": pp["n"], "kpr": round(pp["kpr"], 4), "dpr": round(pp["dpr"], 4),
                        "adr": round(pp["adr"], 2), "kast": round(pp["kast"], 2)})
    lineup_rating = float(np.mean([p["elo"] for p in players])) if players else st["team_elo"][t]
    ec = exp_counts(t)
    # map record last 180 days
    rec = {}
    for m in POOL:
        a = mp180[(mp180.map_name == m) & ((mp180.team1 == t) | (mp180.team2 == t))]
        w = int(((a.team1 == t) & (a.score1_game > a.score2_game)).sum() + ((a.team2 == t) & (a.score2_game > a.score1_game)).sum())
        rec[m] = [w, len(a) - w]
    h = hl_by.get(hkey(t)) if hkey(t) else None
    hlx = {}
    if h is not None:
        for r in h.itertuples():
            if r.Map in POOL:
                played = int(r._5) if pd.notna(r._5) else 0
                hlx[r.Map] = {"n": played, "ct": pct(r._15) if played else None, "t": pct(r._16) if played else None,
                              "pick": pct(r._17), "ban": pct(r._18)}
    TEAMS.append({
        "name": t, "elo": round(st["team_elo"][t], 1), "lineup": round(lineup_rating, 1),
        "form": round(st["form"].get(t, 0.5), 4), "n": st["n_maps"].get(t, 0),
        "last": last_seen[t].date().isoformat(),
        "off": {m: round(st["map_off"].get(f"{t}|||{m}", 0.0), 2) for m in POOL},
        "exp": {m: ec.get(m, 0) for m in POOL},
        "rec": rec, "players": players, "hltv": hlx, "vrs": vrs.get(hkey(t)) if hkey(t) else None,
        "maps180": int(sum(ec.get(m, 0) for m in POOL)), "complete": len(players) >= 5,
    })
    tidx[t] = len(TEAMS) - 1

# ---- compact series list (last 24 months, both teams active) for recent results and H2H ----
s24 = series[(series.datetime >= END - pd.Timedelta(days=730))].sort_values("datetime")
maps_by = {k: g.sort_values("game_id") for k, g in maps.groupby("match_id")}
events, eidx = [], {}
SER = []
for r in s24.itertuples():
    if r.team1 not in tidx and r.team2 not in tidx:
        continue
    if r.tournament not in eidx:
        eidx[r.tournament] = len(events)
        events.append(r.tournament)
    g = maps_by.get(r.match_id)
    mm = [[x.map_name, int(x.score1_game), int(x.score2_game)] for x in g.itertuples()] if g is not None else []
    SER.append([r.datetime.strftime("%Y-%m-%d"), r.team1, r.team2, int(r.score1_match), int(r.score2_match),
                eidx[r.tournament], int(r.bestOf) if pd.notna(r.bestOf) else 3, tiers.get(r.match_id, 3), mm])

# player pool for stand-ins: anyone with 10+ maps seen in the last 400 days
POOLP = []
for pid, pp in pl["players"].items():
    if pp["n"] >= 10 and (END - pd.Timestamp(pp["last"])).days <= 400:
        POOLP.append([int(pid), pp["nick"], COUNTRY.get(int(pid), ""), round(st["player_elo"].get(pid, 1450.0), 1),
                      round(pp["kpr"], 4), round(pp["dpr"], 4), round(pp["adr"], 2), round(pp["kast"], 2), pp["team"]])
print("player pool:", len(POOLP))

out = {
    "pool_players": POOLP,
    "meta": {"data_end": END.strftime("%Y-%m-%d"), "built": pd.Timestamp.now().strftime("%Y-%m-%d"), "vrs_date": VRS_DATE,
             "pool": POOL,
             "test": model["test"], "kills": {"mae": pl["mae"]["kills_map"], "mae_naive": pl["mae"]["kills_map_naive"], "sd": pl["sd_kills"]},
             "markets_eval": mk.get("eval", {})},
    "model": {"w": model["w"], "c": model["c"], "b1": model["b1"], "b2": model["b2"]},
    "pm": {k: pl[k] for k in ("pop", "gamma", "rounds_a", "rounds_b", "res_kills", "res_adr", "mae", "sd_kills")},
    "mk": mk,
    "teams": TEAMS, "events": events, "series": SER,
}
s = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
open("work/data.json", "w").write(s)
os.makedirs("docs", exist_ok=True)
open("docs/data.json", "w").write(s)
print("teams:", len(TEAMS), "| series:", len(SER), "| json KB:", round(len(s) / 1024))
top30 = TEAMS[:30]
print("coverage: HLTV map stats %d/%d, VRS %d/%d, full lineup %d/%d" % (sum(1 for t in TEAMS if t["hltv"]), len(TEAMS),
      sum(1 for t in TEAMS if t["vrs"]), len(TEAMS), sum(1 for t in TEAMS if t["complete"]), len(TEAMS)))
print("WARNING top-30 without HLTV map stats:", [t["name"] for t in top30 if not t["hltv"]])
print("WARNING top-30 without VRS:", [t["name"] for t in top30 if not t["vrs"]])
for n in ("Team Spirit", "FURIA Esports"):
    t = TEAMS[tidx[n]]
    print(n, t["elo"], t["lineup"], [p["nick"] for p in t["players"]], "vrs", t["vrs"], "hltv maps", list(t["hltv"])[:3])
