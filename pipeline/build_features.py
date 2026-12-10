"""Builds point-in-time features for CS2 map-level prediction.

Every feature for a map is computed from matches played strictly before it,
so the training table has no look-ahead leakage.
"""
import json
import math
import os
import re
import sys
from collections import defaultdict, deque

import numpy as np
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CS2_RAW", "data/raw")
OUT = sys.argv[2] if len(sys.argv) > 2 else "work"

K_MAP = 24.0          # Elo step per map for team and players
K_SERIES = 32.0       # Elo step when only the series result is known
K_MAPOFF = 16.0       # step for map-specific offsets
INIT = 1500.0
FORM_ALPHA = 0.12     # EWMA weight for recent form
EXP_DAYS = 180        # window for map experience
import os as _os
MOV = _os.environ.get("MOV", "1") == "1"
K_MAP = float(_os.environ.get("K_MAP", K_MAP))
K_MAPOFF = float(_os.environ.get("K_MAPOFF", K_MAPOFF))
PERF_ALPHA = float(_os.environ.get("PERF_ALPHA", "0.08"))
PERF_KEYS = ("adr", "kast", "kdpr")
POP = {"adr": 75.0, "kast": 70.0, "kdpr": 0.0}


def nick(s):
    if not isinstance(s, str):
        return None
    return re.split(r"\s\(", s)[0].strip()


def expected(diff):
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def load():
    df = pd.read_csv(f"{RAW}/cs2_all_tiers_games.csv", low_memory=False)
    df["datetime"] = pd.to_datetime(df["datetime"])
    tiers = {}
    for t in (1, 2, 3):
        ids = pd.read_csv(f"{RAW}/cs2_tier{t}_games.csv", usecols=["match_id"]).match_id.unique()
        for i in ids:
            tiers[i] = t
    df["tier"] = df.match_id.map(tiers).fillna(3).astype(int)
    return df


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    df = load()
    series = df[df.is_total == True].copy()
    maps = df[(df.is_total == False) & df.map_name.notna() & df.score1_game.notna()].copy()
    maps = maps[maps.score1_game != maps.score2_game]
    maps = maps.sort_values(["datetime", "match_id", "game_id"])
    maps_by_match = {k: g for k, g in maps.groupby("match_id", sort=False)}
    series = series.sort_values(["datetime", "match_id"])

    team_elo = defaultdict(lambda: INIT)
    player_elo = {}
    map_off = defaultdict(float)               # (team, map) -> offset in Elo points
    form = defaultdict(lambda: 0.5)
    n_maps_team = defaultdict(int)
    hist_maps = defaultdict(deque)            # team -> deque[(date, map)] for experience
    last_lineup = {}
    last_seen = {}

    rows = []
    snaps = []
    pool_hist = deque()   # (date, map) across all teams, for the active pool
    perf = {}   # player -> dict of EWMAs

    def lineup_perf(ids):
        out = {}
        for k in PERF_KEYS:
            vals = [perf[p][k] if p in perf else POP[k] for p in ids]
            out[k] = float(np.mean(vals)) if vals else POP[k]
        return out

    def update_perf(r, side, ids, rounds):
        for i, p in enumerate(ids, start=1):
            pass

    def lineup_rating(ids, team):
        vals = [player_elo.get(p, team_elo[team] - 50.0) for p in ids if p is not None]
        return float(np.mean(vals)) if vals else team_elo[team]

    def exp_count(team, mp, now):
        dq = hist_maps[team]
        while dq and (now - dq[0][0]).days > EXP_DAYS:
            dq.popleft()
        return sum(1 for d, m_ in dq if m_ == mp)

    for _, s in series.iterrows():
        mid = s.match_id
        t1, t2 = s.team1, s.team2
        if not isinstance(t1, str) or not isinstance(t2, str):
            continue
        now = s.datetime
        g = maps_by_match.get(mid)
        # ---- pre-series snapshot for veto / series models ----
        while pool_hist and (now - pool_hist[0][0]).days > 90:
            pool_hist.popleft()
        if now >= pd.Timestamp("2025-01-01") and len(pool_hist) > 100:
            cnt = defaultdict(int)
            for _, m_ in pool_hist:
                cnt[m_] += 1
            pool = [m_ for m_, _ in sorted(cnt.items(), key=lambda kv: -kv[1])[:7]]
            if g is not None and len(g):
                r0 = g.iloc[0]
                ids1 = [int(x) for x in (r0.get(f"team1_player{i}_id") for i in range(1, 6)) if pd.notna(x)]
                ids2 = [int(x) for x in (r0.get(f"team2_player{i}_id") for i in range(1, 6)) if pd.notna(x)]
                played = list(g.map_name)
            else:
                ids1, ids2, played = last_lineup.get(t1, []), last_lineup.get(t2, []), []
            lr1, lr2 = lineup_rating(ids1, t1), lineup_rating(ids2, t2)
            snap = dict(match_id=mid, datetime=now, tier=int(s.tier), bestOf=s.bestOf, team1=t1, team2=t2,
                        n1=n_maps_team[t1], n2=n_maps_team[t2],
                        ys=(int(s.score1_match > s.score2_match) if pd.notna(s.score1_match) and s.score1_match != s.score2_match else None),
                        played=played, pool=pool,
                        elo_diff=team_elo[t1] - team_elo[t2], lineup_diff=lr1 - lr2, form_diff=form[t1] - form[t2])
            for m_ in pool:
                snap[f"off|{m_}"] = map_off[(t1, m_)] - map_off[(t2, m_)]
                snap[f"e1|{m_}"] = exp_count(t1, m_, now)
                snap[f"e2|{m_}"] = exp_count(t2, m_, now)
            snaps.append(snap)
        if g is not None and len(g):
            for _, r in g.iterrows():
                mp = r.map_name
                ids1 = [r.get(f"team1_player{i}_id") for i in range(1, 6)]
                ids2 = [r.get(f"team2_player{i}_id") for i in range(1, 6)]
                ids1 = [int(x) for x in ids1 if pd.notna(x)]
                ids2 = [int(x) for x in ids2 if pd.notna(x)]
                lr1, lr2 = lineup_rating(ids1, t1), lineup_rating(ids2, t2)
                pf1, pf2 = lineup_perf(ids1), lineup_perf(ids2)
                feat = dict(
                    match_id=mid, datetime=now, tier=int(s.tier), bestOf=s.bestOf,
                    team1=t1, team2=t2, map_name=mp,
                    elo_diff=team_elo[t1] - team_elo[t2],
                    lineup_diff=lr1 - lr2,
                    mapoff_diff=map_off[(t1, mp)] - map_off[(t2, mp)],
                    form_diff=form[t1] - form[t2],
                    exp1=exp_count(t1, mp, now), exp2=exp_count(t2, mp, now),
                    n1=n_maps_team[t1], n2=n_maps_team[t2],
                    y=int(r.score1_game > r.score2_game),
                    rounds=int(r.score1_game + r.score2_game),
                    rd=int(r.score1_game - r.score2_game),
                    adr_diff=pf1["adr"] - pf2["adr"],
                    kast_diff=pf1["kast"] - pf2["kast"],
                    kdpr_diff=pf1["kdpr"] - pf2["kdpr"],
                )
                rows.append(feat)
                # ---- updates ----
                y = feat["y"]
                rd = abs(r.score1_game - r.score2_game)
                mov = math.log1p(rd) / math.log1p(5) if MOV else 1.0
                e_team = expected(feat["elo_diff"])
                team_elo[t1] += K_MAP * mov * (y - e_team)
                team_elo[t2] -= K_MAP * mov * (y - e_team)
                e_line = expected(feat["lineup_diff"])
                for p in ids1:
                    player_elo[p] = player_elo.get(p, lr1) + K_MAP * mov * (y - e_line)
                for p in ids2:
                    player_elo[p] = player_elo.get(p, lr2) - K_MAP * mov * (y - e_line)
                e_map = expected(feat["elo_diff"] + feat["mapoff_diff"])
                map_off[(t1, mp)] += K_MAPOFF * (y - e_map)
                map_off[(t2, mp)] -= K_MAPOFF * (y - e_map)
                form[t1] = (1 - FORM_ALPHA) * form[t1] + FORM_ALPHA * y
                form[t2] = (1 - FORM_ALPHA) * form[t2] + FORM_ALPHA * (1 - y)
                n_maps_team[t1] += 1
                n_maps_team[t2] += 1
                pool_hist.append((now, mp))
                hist_maps[t1].append((now, mp))
                hist_maps[t2].append((now, mp))
                rounds = feat["rounds"]
                for side in (1, 2):
                    for i in range(1, 6):
                        pid = r.get(f"team{side}_player{i}_id")
                        if pd.isna(pid):
                            continue
                        pid = int(pid)
                        adr, kast, kdd = r.get(f"team{side}_player{i}_adr"), r.get(f"team{side}_player{i}_kast"), r.get(f"team{side}_player{i}_kddiff")
                        obs = {"adr": adr, "kast": kast, "kdpr": (kdd / rounds) if pd.notna(kdd) and rounds else np.nan}
                        cur = perf.setdefault(pid, dict(POP))
                        for k in PERF_KEYS:
                            if pd.notna(obs[k]):
                                cur[k] = (1 - PERF_ALPHA) * cur[k] + PERF_ALPHA * float(obs[k])
                # a map row can miss some player ids: complete with the previous lineup
                for tm, ids in ((t1, ids1), (t2, ids2)):
                    lu = list(ids)
                    for pid in last_lineup.get(tm, []):
                        if len(lu) >= 5:
                            break
                        if pid not in lu:
                            lu.append(pid)
                    last_lineup[tm] = lu
        elif pd.notna(s.score1_match) and pd.notna(s.score2_match) and s.score1_match != s.score2_match:
            y = int(s.score1_match > s.score2_match)
            e = expected(team_elo[t1] - team_elo[t2])
            team_elo[t1] += K_SERIES * (y - e)
            team_elo[t2] -= K_SERIES * (y - e)
            form[t1] = (1 - FORM_ALPHA) * form[t1] + FORM_ALPHA * y
            form[t2] = (1 - FORM_ALPHA) * form[t2] + FORM_ALPHA * (1 - y)
        last_seen[t1] = now
        last_seen[t2] = now

    feats = pd.DataFrame(rows)
    feats.to_parquet(f"{OUT}/map_features.parquet")
    import pickle
    with open(f"{OUT}/snaps.pkl", "wb") as fh:
        pickle.dump(snaps, fh)
    print("snapshots:", len(snaps))
    state = dict(
        team_elo=dict(team_elo),
        player_elo={str(k): v for k, v in player_elo.items()},
        map_off={f"{k[0]}|||{k[1]}": v for k, v in map_off.items()},
        form=dict(form),
        n_maps=dict(n_maps_team),
        last_lineup={k: v for k, v in last_lineup.items()},
        last_seen={k: v.isoformat() for k, v in last_seen.items()},
        perf={str(k): v for k, v in perf.items()},
        hist_maps={k: [(d.isoformat(), m_) for d, m_ in v] for k, v in hist_maps.items()},
    )
    with open(f"{OUT}/state.json", "w") as f:
        json.dump(state, f)
    print("map feature rows:", len(feats), "| teams:", len(team_elo), "| players:", len(player_elo))
    print(feats.tail(3).T)


if __name__ == "__main__":
    main()
