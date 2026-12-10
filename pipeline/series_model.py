"""Map-model fit, veto simulation and series-probability validation (run from the repo root)."""
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score

RNG = np.random.default_rng(7)
COLS = ["elo_diff", "lineup_diff", "mapoff_diff", "form_diff", "exp_diff"]
SPLIT = "2026-05-01"


def fit_map_model(f, end=None):
    d = f[(f.datetime >= "2024-04-01") & (np.minimum(f.n1, f.n2) >= 5)]
    if end:
        d = d[d.datetime < end]
    X = d[COLS].to_numpy(float)
    y = d.y.to_numpy()
    X, y = np.vstack([X, -X]), np.concatenate([y, 1 - y])
    sc = X.std(0)
    m = LogisticRegression(fit_intercept=False).fit(X / sc, y)
    return m.coef_[0] / sc


def map_probs(s, w):
    pool = s["pool"]
    x = np.array([[s["elo_diff"], s["lineup_diff"], s[f"off|{m}"], s["form_diff"],
                   np.log1p(s[f"e1|{m}"]) - np.log1p(s[f"e2|{m}"])] for m in pool])
    return 1 / (1 + np.exp(-(x @ w)))


def shares(s, side):
    c = np.array([s[f"e{side}|{m}"] for m in s["pool"]], float)
    return (c + 1) / (c.sum() + len(c))


SEQ = {  # (actor 0=A/1=B, action) ; leftover map is the decider
    1: [(0, "ban"), (1, "ban"), (0, "ban"), (1, "ban"), (0, "ban"), (1, "ban")],
    3: [(0, "ban"), (1, "ban"), (0, "pick"), (1, "pick"), (0, "ban"), (1, "ban")],
    5: [(0, "ban"), (1, "ban"), (0, "pick"), (1, "pick"), (0, "pick"), (1, "pick")],
}


def simulate(UA, UB, bo, n=4000):
    """Returns array (n, n_maps_played) of map indices in play order (decider last)."""
    k = len(UA)
    avail = np.ones((n, k), bool)
    first = RNG.random(n) < 0.5          # who is team A in the veto
    picks = []
    for actor, act in SEQ[bo]:
        U = np.where(((actor == 0) == first)[:, None], UA[None, :], UB[None, :])
        score = (U if act == "pick" else -U) + RNG.gumbel(size=(n, k))
        score[~avail] = -np.inf
        c = score.argmax(1)
        avail[np.arange(n), c] = False
        if act == "pick":
            picks.append(c)
    decider = avail.argmax(1)
    picks.append(decider)
    return np.stack(picks, 1)


def series_prob(p_maps, bo):
    """p_maps: (n, n_maps) win prob of team1 per map in play order."""
    need = bo // 2 + 1
    n, L = p_maps.shape
    # DP over wins of team1 / team2
    state = np.zeros((n, need + 1, need + 1))
    state[:, 0, 0] = 1
    win = np.zeros(n)
    for j in range(L):
        new = np.zeros_like(state)
        p = p_maps[:, j][:, None]
        for a in range(need):
            for b in range(need):
                st = state[:, a, b]
                new[:, a + 1, b] += st * p[:, 0]
                new[:, a, b + 1] += st * (1 - p[:, 0])
        win += new[:, need, :need].sum(1)
        new[:, need, :] = 0
        new[:, :, need] = 0
        state = new
    return win


def predict_series(s, w, b1, b2, n=4000):
    p = map_probs(s, w)
    lg = np.log(p / (1 - p))
    UA = b1 * lg + b2 * np.log(shares(s, 1))
    UB = -b1 * lg + b2 * np.log(shares(s, 2))
    bo = int(s["bestOf"]) if s["bestOf"] in (1, 3, 5) else 3
    order = simulate(UA, UB, bo, n)
    pm = p[order]
    ps = series_prob(pm, bo).mean()
    k = len(p)
    play = np.zeros(k)
    for j in range(order.shape[1] if bo > 1 else 1):
        play += np.bincount(order[:, j], minlength=k)
    # prob each map is played at all: decider in bo3 is only played if 1-1
    if bo == 3:
        p1, p2 = pm[:, 0], pm[:, 1]
        dec_played = p1 * (1 - p2) + (1 - p1) * p2
        play = np.bincount(order[:, 0], minlength=k) + np.bincount(order[:, 1], minlength=k) \
            + np.bincount(order[:, 2], weights=dec_played, minlength=k)
    elif bo == 1:
        play = np.bincount(order[:, -1], minlength=k).astype(float)
    return ps, p, play / n, order


def main():
    f = pd.read_parquet("work/map_features.parquet")
    f["exp_diff"] = np.log1p(f.exp1) - np.log1p(f.exp2)
    snaps = pickle.load(open("work/snaps.pkl", "rb"))
    w_tr = fit_map_model(f, end=SPLIT)

    # ---- fit veto preference weights on pre-test bo3 series ----
    val = [s for s in snaps if pd.Timestamp("2025-06-01") <= s["datetime"] < pd.Timestamp(SPLIT)
           and s["bestOf"] == 3 and len(s["played"]) >= 2 and all(m in s["pool"] for m in s["played"][:2])
           and min(s["n1"], s["n2"]) >= 10]
    val = val[-700:]
    print("veto fit series:", len(val))

    def pick_ll(sample, b1, b2, n=1500):
        ll = []
        for s in sample:
            p = map_probs(s, w_tr)
            lg = np.log(p / (1 - p))
            UA = b1 * lg + b2 * np.log(shares(s, 1))
            UB = -b1 * lg + b2 * np.log(shares(s, 2))
            o = simulate(UA, UB, 3, n)
            pool = s["pool"]
            a, b = pool.index(s["played"][0]), pool.index(s["played"][1])
            hit = ((o[:, 0] == a) & (o[:, 1] == b)) | ((o[:, 0] == b) & (o[:, 1] == a))
            ll.append(np.log((hit.sum() + 0.5) / (n + 1)))
        return float(np.mean(ll))

    grid = [(b1, b2) for b1 in (1.0, 2.0, 3.0, 4.0) for b2 in (0.5, 1.0, 1.5)]
    scores = {g: pick_ll(val, *g) for g in grid}
    for g, v in sorted(scores.items(), key=lambda kv: -kv[1])[:6]:
        print("  b1=%.1f b2=%.1f  ll=%.4f" % (g[0], g[1], v))
    b1, b2 = max(scores, key=scores.get)
    print("uniform-pick baseline ll:", np.log(1 / 21))

    # ---- one calibration for everything: shrink the map logit by c, fitted on pre-test series ----
    cal = [x for x in snaps if pd.Timestamp("2025-06-01") <= x["datetime"] < pd.Timestamp(SPLIT) and x["ys"] is not None
           and min(x["n1"], x["n2"]) >= 5 and x["bestOf"] in (1, 3, 5)]
    cal = cal[-900:]
    yc = np.array([x["ys"] for x in cal])

    def cal_ll(c):
        q = np.clip([predict_series(x, w_tr * c, b1, b2, n=1000)[0] for x in cal], 1e-4, 1 - 1e-4)
        return log_loss(yc, q)
    cands = {c: cal_ll(c) for c in (0.6, 0.7, 0.8, 0.9, 1.0)}
    c0 = min(cands, key=cands.get)
    for c in (c0 - 0.05, c0 + 0.05):
        cands[round(c, 2)] = cal_ll(c)
    c_map = float(min(cands, key=cands.get))
    print("map-logit calibration:", {k: round(v, 4) for k, v in sorted(cands.items())}, "-> c =", c_map)
    # Elo-only baseline, fitted on the same calibration window
    k_elo = float(LogisticRegression(fit_intercept=False, C=1e6).fit(np.array([[x["elo_diff"]] for x in cal]), yc).coef_[0][0])

    # ---- test: series outcome + map selection ----
    test = [s for s in snaps if s["datetime"] >= pd.Timestamp(SPLIT) and s["ys"] is not None
            and min(s["n1"], s["n2"]) >= 5 and s["bestOf"] in (1, 3, 5)]
    print("test series:", len(test))
    wc = w_tr * c_map
    ps, ys, pe, tiers, hits, hits0 = [], [], [], [], [], []
    for s in test:
        pr, p, play, _ = predict_series(s, wc, b1, b2, n=2000)
        ps.append(pr); ys.append(s["ys"]); tiers.append(s["tier"])
        pe.append(1 / (1 + np.exp(-k_elo * s["elo_diff"])))
        if s["bestOf"] == 3 and len(s["played"]) >= 2:
            play0 = predict_series(s, wc, 0.0, 1.0, n=1000)[2]      # baseline: each team just plays its usual maps
            for m in s["played"][:2]:
                if m in s["pool"]:
                    hits.append(play[s["pool"].index(m)]); hits0.append(play0[s["pool"].index(m)])
    ps, ys, pe, tiers = map(np.array, (ps, ys, pe, tiers))
    ps = np.clip(ps, 1e-4, 1 - 1e-4)
    t1 = tiers == 1

    def mets(p, mask=slice(None)):
        return {"auc": float(roc_auc_score(ys[mask], p[mask])), "acc": float(accuracy_score(ys[mask], p[mask] > .5)),
                "logloss": float(log_loss(ys[mask], p[mask])), "brier": float(brier_score_loss(ys[mask], p[mask]))}
    m_all, m_t1, m_elo = mets(ps), mets(ps, t1), mets(pe)
    print("  series model     ", {k: round(v, 4) for k, v in m_all.items()})
    print("  series model t1  ", {k: round(v, 4) for k, v in m_t1.items()})
    print("  Elo-only baseline", {k: round(v, 4) for k, v in m_elo.items()})
    print("  maps picked: model %.3f | usual-maps baseline %.3f | random %.3f" % (np.mean(hits), np.mean(hits0), 2 / 7))
    bins = [0, .2, .35, .5, .65, .8, 1]
    cb = pd.DataFrame({"p": ps, "y": ys, "b": pd.cut(ps, bins)}).groupby("b", observed=True).agg(n=("y", "size"), pred=("p", "mean"), real=("y", "mean"))
    print(cb.round(3))
    calib = [{"lo": float(i.left), "hi": float(i.right), "n": int(r.n), "pred": float(r.pred), "real": float(r.real)} for i, r in cb.iterrows()]

    # ---- map-level test metrics with the same calibrated weights ----
    d = f[(f.datetime >= SPLIT) & (np.minimum(f.n1, f.n2) >= 5)]
    pm = 1 / (1 + np.exp(-(d[COLS].to_numpy(float) @ wc)))
    map_m = {"auc": float(roc_auc_score(d.y, pm)), "auc_t1": float(roc_auc_score(d.y[d.tier == 1], pm[(d.tier == 1).to_numpy()])),
             "logloss": float(log_loss(d.y, pm)), "n": int(len(d))}
    print("  maps:", {k: round(v, 4) for k, v in map_m.items()})

    w_all = fit_map_model(f)
    json.dump({"w": list(map(float, w_all)), "w_tr": list(map(float, w_tr)), "c": c_map, "cols": COLS, "b1": b1, "b2": b2, "a_cal": 1.0,
               "test": {"from": SPLIT, "to": str(f.datetime.max().date()), "n_series": int(len(ys)), "n_series_t1": int(t1.sum()),
                        "series": m_all, "series_t1": m_t1, "elo_baseline": m_elo, "maps": map_m,
                        "pick_hit": float(np.mean(hits)), "pick_hit_baseline": float(np.mean(hits0)), "calibration": calib}},
              open("work/model.json", "w"), indent=1)
    print("final weights:", dict(zip(COLS, np.round(w_all, 5))), "| c =", c_map)


if __name__ == "__main__":
    main()
