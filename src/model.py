"""Compare models for TADF emitter properties under random vs scaffold-grouped CV."""
import json, time
import numpy as np, pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
from featurise import DESC

def sc(y, p) -> dict[str, float]:
    """Mean absolute error, root mean squared error and R2 for one set of predictions."""
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}

def main() -> None:
    """Compare models on both targets under random and scaffold-grouped CV."""
    d = np.load("data/features.npz")
    D, F, Y = d["D"], d["F"], d["y"]
    XD = D.astype(np.float32)
    XF = np.hstack([D, F]).astype(np.float32)
    scaf = pd.read_csv("data/scaffolds.csv")["scaffold"].values

    runs = [
        ("Mean baseline",            DummyRegressor(strategy="mean"), "desc"),
        ("Ridge regression",         make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3,3,13))), "desc"),
        ("Random forest",            RandomForestRegressor(100, min_samples_leaf=5, n_jobs=2, random_state=SEED), "desc"),
        ("Gradient boosting",        HistGradientBoostingRegressor(max_iter=400, random_state=SEED), "desc"),
        ("Gradient boosting + FP",   HistGradientBoostingRegressor(max_iter=250, random_state=SEED), "fp"),
    ]
    splits = {"random":   (KFold(5, shuffle=True, random_state=SEED), None),
              "scaffold": (GroupKFold(n_splits=5), scaf)}

    results, preds = {}, {}
    for ti, tname in [(0, "st_gap"), (1, "osc")]:
        y = Y[:, ti]
        results[tname] = {}
        for sname, (cv, groups) in splits.items():
            results[tname][sname] = {}
            for mname, mdl, feat in runs:
                if tname == "osc" and mname not in ("Mean baseline", "Gradient boosting + FP"):
                    continue
                X = XD if feat == "desc" else XF
                t = time.time()
                kw = {"groups": groups} if groups is not None else {}
                p = cross_val_predict(mdl, X, y, cv=cv, **kw)
                results[tname][sname][mname] = sc(y, p)
                if sname == "scaffold":
                    preds[f"{tname}_{mname}"] = p
                print(f"{tname:7s} {sname:9s} {mname:24s} "
                      f"MAE={results[tname][sname][mname]['MAE']:.4f} "
                      f"R2={results[tname][sname][mname]['R2']:.3f} "
                      f"({time.time()-t:.0f}s)", flush=True)
                json.dump(results, open("data/results.json", "w"), indent=2)
    np.savez_compressed("data/preds_scaffold.npz", **preds)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
