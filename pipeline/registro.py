"""Prediction log: stores the model's pre-match prediction and later the result.

    python pipeline/registro.py log     # after odds.py: logs fixtures starting in the next 36 h
    python pipeline/registro.py settle  # after a data update: fills in results from data/raw

Predictions are for Bo3 (fixtures do not say the format); settle stores the real
format so the page can leave out series that were not Bo3. Each run also records
the latest Pinnacle price before the start ("close"), to measure closing-line value.
Uses the same model, veto simulation and calibration as the web page.
"""
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import series_model as sm  # noqa: E402

OUT = "docs/predicciones.json"
RAW = os.environ.get("CS2_RAW", "data/raw")


def load_log():
    if os.path.exists(OUT):
        try:
            return json.load(open(OUT))
        except ValueError:
            pass
    return {"items": []}


def predict(D, t1, t2, bo=3):
    T = {t["name"]: t for t in D["teams"]}
    A, B, pool = T[t1], T[t2], D["meta"]["pool"]
    s = dict(pool=pool, bestOf=bo, elo_diff=A["elo"] - B["elo"], lineup_diff=A["lineup"] - B["lineup"],
             form_diff=A["form"] - B["form"])
    for m in pool:
        s[f"off|{m}"] = A["off"][m] - B["off"][m]
        s[f"e1|{m}"], s[f"e2|{m}"] = A["exp"][m], B["exp"][m]
    m = D["model"]
    ps = sm.predict_series(s, np.array(m["w"]) * m.get("c", 1.0), m["b1"], m["b2"], n=8000)[0]
    return float(min(max(ps, 1e-6), 1 - 1e-6))


def log():
    if not os.path.exists("docs/odds.json"):
        print("No hay docs/odds.json: nada que registrar.")
        return
    D = json.load(open("docs/data.json"))
    names = {t["name"] for t in D["teams"]}
    reg = load_log()
    seen = {x["id"] for x in reg["items"]}
    now = dt.datetime.now(dt.timezone.utc)
    added = 0
    fixtures = json.load(open("docs/odds.json")).get("fixtures", [])
    # closing-line proxy: keep the latest Pinnacle (or best) price for pending, not-yet-started items
    latest = {f["id"]: f.get("odds") or {} for f in fixtures}
    for x in reg["items"]:
        o = latest.get(x["id"])
        if x.get("result") is None and o and x.get("start", "") > now.strftime("%Y-%m-%dT%H:%M:%SZ"):
            x["close"] = o.get("pinnacle") or [max(v[i] for v in o.values()) for i in (0, 1)]
    for f in fixtures:
        if f["id"] in seen or f.get("team1") not in names or f.get("team2") not in names or not f.get("odds"):
            continue
        try:
            start = dt.datetime.fromisoformat(f["start"].replace("Z", "+00:00"))
        except ValueError:
            continue
        if not now <= start <= now + dt.timedelta(hours=36):
            continue
        odds = f["odds"]
        best = [max(o[i] for o in odds.values()) for i in (0, 1)]
        ref = odds.get("pinnacle") or [len(odds) / sum(1 / o[i] for o in odds.values()) for i in (0, 1)]
        market = (1 / ref[0]) / (1 / ref[0] + 1 / ref[1])
        reg["items"].append({"id": f["id"], "logged": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "start": f["start"],
                             "tournament": f.get("tournament", ""), "team1": f["team1"], "team2": f["team2"], "bo": 3,
                             "p1": round(predict(D, f["team1"], f["team2"]), 4), "best": best, "pin": odds.get("pinnacle"),
                             "market": round(market, 4), "result": None})
        added += 1
    json.dump(reg, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"Registradas {added} predicciones nuevas ({len(reg['items'])} en total).")


def settle():
    import pandas as pd
    reg = load_log()
    pending = [x for x in reg["items"] if x.get("result") is None]
    if not pending:
        print("No hay predicciones pendientes.")
        return
    df = pd.read_csv(f"{RAW}/cs2_all_tiers_games.csv", low_memory=False)
    s = df[(df.is_total == True) & df.score1_match.notna()].copy()  # noqa: E712
    s["datetime"] = pd.to_datetime(s.datetime, utc=True)
    done = 0
    for x in pending:
        start = pd.Timestamp(x["start"])
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        c = s[(((s.team1 == x["team1"]) & (s.team2 == x["team2"])) | ((s.team1 == x["team2"]) & (s.team2 == x["team1"])))
              & ((s.datetime - start).abs() <= pd.Timedelta(days=2))]
        if c.empty:
            continue
        r = c.iloc[(c.datetime - start).abs().argsort().iloc[0]]
        a, b = (int(r.score1_match), int(r.score2_match)) if r.team1 == x["team1"] else (int(r.score2_match), int(r.score1_match))
        if a == b:
            continue
        x["result"], x["score"] = int(a > b), f"{a}-{b}"
        x["bo_real"] = int(r.bestOf) if pd.notna(r.bestOf) else None
        done += 1
    json.dump(reg, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"Resultados añadidos: {done} de {len(pending)} pendientes.")


if __name__ == "__main__":
    {"log": log, "settle": settle}[sys.argv[1] if len(sys.argv) > 1 else "log"]()
