"""Point-in-time player stat projections (KPR, DPR, ADR, KAST) with opponent adjustment."""
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

RAW = os.environ.get("CS2_RAW", "data/raw")
SPLIT = pd.Timestamp("2026-05-01")
ALPHA = 0.08          # EWMA weight
SHRINK = 8.0          # pseudo-maps of population prior
STATS = ["kpr", "dpr", "adr", "kast"]


def nick(s):
    return re.split(r"\s\(", s)[0].strip() if isinstance(s, str) else None


def main():
    M = json.load(open("work/model.json"))
    w_val = np.array(M["w_tr"]) * M["c"]   # validation: weights fitted only before the test window
    feats = pd.read_parquet("work/map_features.parquet")
    feats["exp_diff"] = np.log1p(feats.exp1) - np.log1p(feats.exp2)
    x = feats[["elo_diff", "lineup_diff", "mapoff_diff", "form_diff", "exp_diff"]].to_numpy(float)
    feats["logit1"] = x @ w_val
    key = feats.set_index(["match_id", "map_name"])["logit1"]

    df = pd.read_csv(f"{RAW}/cs2_all_tiers_games.csv", low_memory=False)
    df["datetime"] = pd.to_datetime(df.datetime)
    m = df[(df.is_total == False) & df.map_name.notna() & df.score1_game.notna()].copy()
    m = m.sort_values(["datetime", "match_id", "game_id"])
    recs = []
    for _, r in m.iterrows():
        rounds = r.score1_game + r.score2_game
        try:
            lg = key.loc[(r.match_id, r.map_name)]
            lg = float(lg.iloc[0]) if isinstance(lg, pd.Series) else float(lg)
        except KeyError:
            continue
        for side, sign, team in ((1, 1, r.team1), (2, -1, r.team2)):
            for i in range(1, 6):
                pid = r.get(f"team{side}_player{i}_id")
                k, d = r.get(f"team{side}_player{i}_kills"), r.get(f"team{side}_player{i}_deaths")
                if pd.isna(pid) or pd.isna(k) or not rounds:
                    continue
                recs.append(dict(pid=int(pid), nick=nick(r.get(f"team{side}_player{i}")), team=team,
                                 datetime=r.datetime, map=r.map_name, rounds=rounds, logit=sign * lg,
                                 kpr=k / rounds, dpr=d / rounds, adr=r.get(f"team{side}_player{i}_adr"),
                                 kast=r.get(f"team{side}_player{i}_kast"),
                                 kills=k))
    p = pd.DataFrame(recs).sort_values("datetime").reset_index(drop=True)
    pop = {s: float(p[s].mean()) for s in STATS}
    print("player-map rows:", len(p), "| population:", {k: round(v, 3) for k, v in pop.items()})

    # sequential point-in-time projections
    state = {}
    proj = {s: np.empty(len(p)) for s in STATS}
    nprev = np.empty(len(p))
    for idx, r in enumerate(p.itertuples(index=False)):
        st = state.get(r.pid)
        n = st["n"] if st else 0
        for s in STATS:
            e = st[s] if st else pop[s]
            neff = min(n, 1 / ALPHA)
            proj[s][idx] = (neff * e + SHRINK * pop[s]) / (neff + SHRINK)
        nprev[idx] = n
        if st is None:
            st = {s: pop[s] for s in STATS}
            st["n"] = 0
            state[r.pid] = st
        for s in STATS:
            v = getattr(r, s)
            if pd.notna(v):
                st[s] = v if st["n"] == 0 else (1 - ALPHA) * st[s] + ALPHA * v
        st["n"] += 1
        st["nick"], st["team"], st["last"] = r.nick, r.team, r.datetime
    for s in STATS:
        p[f"proj_{s}"] = proj[s]
    p["nprev"] = nprev

    # opponent adjustment: residual ~ gamma * logit(win prob)
    tr = p[(p.datetime < SPLIT) & (p.nprev >= 5)]
    te = p[(p.datetime >= SPLIT) & (p.nprev >= 5)]
    gam = {}
    for s in STATS:
        a = tr.dropna(subset=[s])
        gam[s] = float(LinearRegression(fit_intercept=False).fit(a[["logit"]], a[s] - a[f"proj_{s}"]).coef_[0])
    print("opponent adjustment gamma:", {k: round(v, 4) for k, v in gam.items()})
    for s in STATS:
        a = te.dropna(subset=[s])
        mae_proj = np.abs(a[s] - (a[f"proj_{s}"] + gam[s] * a.logit)).mean()
        mae_pop = np.abs(a[s] - pop[s]).mean()
        print(f"  {s:5s} MAE model={mae_proj:.4f}  vs population mean={mae_pop:.4f}  ({(1 - mae_proj / mae_pop) * 100:.1f}% better)")
    # expected rounds per map from closeness |p-0.5|, fitted before the test window
    mf = feats[(feats.datetime >= "2025-01-01") & (feats.datetime < SPLIT)].copy()
    mf["close"] = np.abs(1 / (1 + np.exp(-mf.logit1)) - 0.5)
    rr = LinearRegression().fit(mf[["close"]], mf.rounds)
    print("rounds ~ %.2f + %.2f*|p-0.5|" % (rr.intercept_, rr.coef_[0]))
    # kills per map as the web predicts them: expected rounds, not the real ones
    a = te.copy()
    a["exp_rounds"] = rr.intercept_ + rr.coef_[0] * np.abs(1 / (1 + np.exp(-a.logit)) - 0.5)
    kills_hat = (a.proj_kpr + gam["kpr"] * a.logit) * a.exp_rounds
    print(f"  kills/map MAE={np.abs(a.kills - kills_hat).mean():.2f}  vs naive={np.abs(a.kills - pop['kpr'] * a.exp_rounds).mean():.2f}")
    res_k = (a.kills - kills_hat).quantile([.1, .25, .75, .9]).round(2).to_dict()
    sd_k = float((a.kills - kills_hat).std())
    print(f"  kills residual sd per map: {sd_k:.2f}")
    aa = a.dropna(subset=["adr"]); res_adr = (aa.adr - (aa.proj_adr + gam["adr"] * aa.logit)).quantile([.1, .25, .75, .9]).round(2).to_dict()
    print("  kills residual quantiles:", res_k, "| adr:", res_adr)


    inside = float(((a.kills - kills_hat >= res_k[0.25]) & (a.kills - kills_hat <= res_k[0.75])).mean())
    print(f"  share of maps inside the 25-75% range: {inside:.2f}")
    out = {"pop": pop, "gamma": gam, "res_kills": {str(k): v for k, v in res_k.items()}, "res_adr": {str(k): v for k, v in res_adr.items()},
           "mae": {"kills_map": float(np.abs(a.kills - kills_hat).mean()), "kills_map_naive": float(np.abs(a.kills - pop["kpr"] * a.exp_rounds).mean())}, "sd_kills": sd_k, "rounds_a": float(rr.intercept_), "rounds_b": float(rr.coef_[0]),
           "players": {str(pid): {"nick": st["nick"], "team": st["team"], "n": st["n"], "last": st["last"].isoformat(),
                                  **{s: (min(st["n"], 1 / ALPHA) * st[s] + SHRINK * pop[s]) / (min(st["n"], 1 / ALPHA) + SHRINK) for s in STATS}}
                       for pid, st in state.items()}}
    json.dump(out, open("work/players.json", "w"))


if __name__ == "__main__":
    main()
