import numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score

f = pd.read_parquet("work/map_features.parquet")
f["exp_diff"] = np.log1p(f.exp1) - np.log1p(f.exp2)
f["nmin"] = np.minimum(f.n1, f.n2)
f = f[f.datetime >= "2024-04-01"]            # Elo warm-up
f = f[f.nmin >= 5]

def X(d, cols):
    return d[cols].to_numpy(float)

def sym(d, cols):
    a = X(d, cols); y = d.y.to_numpy()
    return np.vstack([a, -a]), np.concatenate([y, 1 - y])

split = "2026-05-01"
tr, te = f[f.datetime < split], f[f.datetime >= split]
print("train", len(tr), "test", len(te))
SETS = {
 "elo": ["elo_diff"],
 "elo+lineup": ["elo_diff","lineup_diff"],
 "full": ["elo_diff","lineup_diff","mapoff_diff","form_diff","exp_diff"],
 "full+perf": ["elo_diff","lineup_diff","mapoff_diff","form_diff","exp_diff","adr_diff","kast_diff","kdpr_diff"],
}
res = {}
for name, cols in SETS.items():
    Xa, ya = sym(tr, cols)
    sc = Xa.std(0)
    m = LogisticRegression(fit_intercept=False, C=1.0).fit(Xa/sc, ya)
    p = m.predict_proba(X(te, cols)/sc)[:,1]
    res[name] = dict(auc=roc_auc_score(te.y,p), logloss=log_loss(te.y,p), brier=brier_score_loss(te.y,p), acc=accuracy_score(te.y,p>0.5))
    print(f"{name:12s}", {k: round(v,4) for k,v in res[name].items()}, "coefs", dict(zip(cols, np.round(m.coef_[0]/sc,5))))
# tier-1 only test
cols = SETS["full+perf"]; Xa, ya = sym(tr, cols); sc = Xa.std(0)
m = LogisticRegression(fit_intercept=False).fit(Xa/sc, ya)
t1 = te[te.tier==1]; p = m.predict_proba(X(t1,cols)/sc)[:,1]
print("full on tier1 test:", len(t1), round(roc_auc_score(t1.y,p),4), round(accuracy_score(t1.y,p>0.5),4))
# calibration table
p = m.predict_proba(X(te,cols)/sc)[:,1]
b = pd.cut(p, [0,.2,.3,.4,.5,.6,.7,.8,1])
print(pd.DataFrame({"p":p,"y":te.y.values,"b":b}).groupby("b",observed=True).agg(n=("y","size"),pred=("p","mean"),real=("y","mean")).round(3))
