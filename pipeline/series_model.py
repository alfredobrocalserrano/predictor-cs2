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

    # ---- series calibration (Platt on logit) fitted before the test window ----
    cal = [x for x in snaps if pd.Timestamp("2025-06-01") <= x["datetime"] < pd.Timestamp(SPLIT) and x["ys"] is not None
           and min(x["n1"], x["n2"]) >= 5 and x["bestOf"] in (1, 3, 5)]
    cal = cal[-1200:]
    lp = np.array([np.log((q := predict_series(x, w_tr, b1, b2, n=1500)[0]) / (1 - q)) for x in cal])
    yc = np.array([x["ys"] for x in cal])
    a_cal = float(LogisticRegression(fit_intercept=False, C=1e6).fit(lp[:, None], yc).coef_[0][0])
    print("series calibration slope:", round(a_cal, 3))

    # ---- test: series outcome + map selection ----
    test = [s for s in snaps if s["datetime"] >= pd.Timestamp(SPLIT) and s["ys"] is not None
            and min(s["n1"], s["n2"]) >= 5 and s["bestOf"] in (1, 3, 5)]
    print("test series:", len(test))
    ps, ys, pe, tiers = [], [], [], []
    hits, n_pick = [], 0
    for s in test:
        pr, p, play, _ = predict_series(s, w_tr, b1, b2, n=2000)
        ps.append(pr); ys.append(s["ys"]); tiers.append(s["tier"])
        pe.append(1 / (1 + np.exp(-(w_tr[0] * s["elo_diff"] + w_tr[1] * s["lineup_diff"] + w_tr[3] * s["form_diff"]))))
        if s["bestOf"] == 3 and len(s["played"]) >= 2:
            for m in s["played"][:2]:
                if m in s["pool"]:
                    hits.append(play[s["pool"].index(m)])
    ps, ys, pe, tiers = map(np.array, (ps, ys, pe, tiers))
    def rep(name, p, mask=slice(None)):
        print(f"  {name:28s} auc={roc_auc_score(ys[mask], p[mask]):.4f} logloss={log_loss(ys[mask], p[mask]):.4f} "
              f"brier={brier_score_loss(ys[mask], p[mask]):.4f} acc={accuracy_score(ys[mask], p[mask] > .5):.4f}")
    rep("series (veto sim, raw)", ps)
    ps = 1 / (1 + np.exp(-a_cal * np.log(ps / (1 - ps))))
    rep("series (veto sim, calibrated)", ps)
    rep("series (single map prob)", pe)
    rep("series veto sim — tier1", ps, tiers == 1)
    print("  mean prob given to maps actually picked (bo3):", round(float(np.mean(hits)), 3), "| naive 2/7 =", round(2 / 7, 3))
    b = pd.cut(ps, [0, .2, .35, .5, .65, .8, 1])
    print(pd.DataFrame({"p": ps, "y": ys, "b": b}).groupby("b", observed=True).agg(n=("y", "size"), pred=("p", "mean"), real=("y", "mean")).round(3))

    w_all = fit_map_model(f)
    json.dump({"w": list(map(float, w_all)), "cols": COLS, "b1": b1, "b2": b2, "a_cal": a_cal,
               "test": {"series_auc": float(roc_auc_score(ys, ps)), "series_acc": float(accuracy_score(ys, ps > .5)),
                        "n_series": int(len(ys)), "pick_hit": float(np.mean(hits))}},
              open("work/model.json", "w"), indent=1)
    print("final weights:", dict(zip(COLS, np.round(w_all, 5))))


if __name__ == "__main__":
    main()
