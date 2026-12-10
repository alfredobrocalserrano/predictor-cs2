"""Round-level market models for a single map.

Given a team's win probability on a map (from the map model), estimates:
- P(team wins the map by at least k rounds)  -> round handicaps
- P(total rounds on the map > L)             -> round totals and overtime
Each event is a logistic regression on the map-model logit, fitted before the
test window and checked on it against a constant base rate.
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

SPLIT = "2026-05-01"
K_MARGIN = list(range(2, 10))                       # win by >= k rounds
L_TOTAL = [18.5, 19.5, 20.5, 21.5, 22.5, 23.5, 24.5]   # > 24.5 means overtime


def main():
    M = json.load(open("work/model.json"))
    w = np.array(M["w_tr"]) * M["c"]     # fitted and checked only with pre-test weights
    f = pd.read_parquet("work/map_features.parquet")
    f["exp_diff"] = np.log1p(f.exp1) - np.log1p(f.exp2)
    f["lg"] = f[["elo_diff", "lineup_diff", "mapoff_diff", "form_diff", "exp_diff"]].to_numpy(float) @ w
    f = f[(f.datetime >= "2024-04-01") & (f.rounds >= 13) & (f.rd.abs() <= 13)]
    both = pd.concat([f.assign(s=1), f.assign(lg=-f.lg, rd=-f.rd, s=-1)])
    tr, te = both[both.datetime < SPLIT], both[both.datetime >= SPLIT]
    out = {"margin": {}, "total": {}, "eval": {}}
    print("event                  test brier  base-rate brier")
    for k in K_MARGIN:
        m = LogisticRegression(C=1e4).fit(tr[["lg"]], tr.rd >= k)
        p = m.predict_proba(te[["lg"]])[:, 1]
        base = np.full(len(te), (tr.rd >= k).mean())
        out["margin"][str(k)] = [float(m.intercept_[0]), float(m.coef_[0][0])]
        out["eval"][f"margin{k}"] = [float(brier_score_loss(te.rd >= k, p)), float(brier_score_loss(te.rd >= k, base))]
        print(f"  wins by >= {k:<2d} rounds   {brier_score_loss(te.rd >= k, p):.4f}      {brier_score_loss(te.rd >= k, base):.4f}")
    one = f.assign(a=f.lg.abs())                      # totals do not depend on which side
    tr1, te1 = one[one.datetime < SPLIT], one[one.datetime >= SPLIT]
    for L in L_TOTAL:
        m = LogisticRegression(C=1e4).fit(tr1[["a"]], tr1.rounds > L)
        p = m.predict_proba(te1[["a"]])[:, 1]
        base = np.full(len(te1), (tr1.rounds > L).mean())
        out["total"][str(L)] = [float(m.intercept_[0]), float(m.coef_[0][0])]
        out["eval"][f"total{L}"] = [float(brier_score_loss(te1.rounds > L, p)), float(brier_score_loss(te1.rounds > L, base))]
        print(f"  total > {L:<5}          {brier_score_loss(te1.rounds > L, p):.4f}      {brier_score_loss(te1.rounds > L, base):.4f}   (test rate {(te1.rounds > L).mean():.2f})")
    json.dump(out, open("work/markets.json", "w"), indent=1)


if __name__ == "__main__":
    main()
