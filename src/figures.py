"""Figures: target distributions, predicted vs actual, permutation importance, error analysis."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold
from featurise import DESC

C = {"obs": "#4C72B0", "pred": "#DD8452", "ref": "#555555"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

def main() -> None:
    """Write the four figures, the importance table and the largest errors."""
    d = np.load("data/features.npz"); D, F, Y = d["D"], d["F"], d["y"]
    scaf = pd.read_csv("data/scaffolds.csv")["scaffold"].values
    P = np.load("data/preds_scaffold.npz")
    res = json.load(open("data/results.json"))

    # 1. distributions
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.9))
    ax[0].hist(Y[:, 0], bins=80, color=C["obs"])
    ax[0].set_xlabel("singlet–triplet gap $\\Delta E_{ST}$ (eV)"); ax[0].set_ylabel("molecules")
    ax[0].set_title("Smaller gap = better TADF emitter")
    ax[1].hist(np.log10(Y[:, 1] + 1e-6), bins=80, color=C["obs"])
    ax[1].set_xlabel("log$_{10}$ oscillator strength"); ax[1].set_title("Larger = brighter")
    fig.tight_layout(); fig.savefig("figures/01_distributions.png"); plt.close(fig)

    # 2. predicted vs actual (scaffold split, best model)
    best = max((m for m in res["st_gap"]["scaffold"] if m != "Mean baseline"),
               key=lambda m: res["st_gap"]["scaffold"][m]["R2"])
    p = P[f"st_gap_{best}"]; y = Y[:, 0]
    idx = np.random.default_rng(0).choice(len(y), 20000, replace=False)
    fig, ax = plt.subplots(figsize=(3.9, 3.7))
    ax.hexbin(y[idx], p[idx], gridsize=60, mincnt=1, cmap="Blues", bins="log")
    lim = [y.min(), y.max()]
    ax.plot(lim, lim, color=C["ref"], lw=1, ls="--", label="perfect")
    r = res["st_gap"]["scaffold"][best]
    ax.set_xlabel("DFT $\\Delta E_{ST}$ (eV)"); ax.set_ylabel("predicted (eV)")
    ax.set_title(f"{best}, scaffold split\nMAE {r['MAE']:.3f} eV, R$^2$ {r['R2']:.2f}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("figures/02_pred_vs_actual.png"); plt.close(fig)

    # 3. permutation importance on descriptors (one held-out scaffold fold)
    tr, te = next(GroupKFold(n_splits=5).split(D, y, groups=scaf))
    m = RandomForestRegressor(100, min_samples_leaf=5, n_jobs=2, random_state=0).fit(D[tr], y[tr])
    sub = np.random.default_rng(0).choice(te, min(20000, len(te)), replace=False)
    imp = permutation_importance(m, D[sub], y[sub], n_repeats=5, random_state=0, n_jobs=2)
    order = np.argsort(imp.importances_mean)[-12:]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.barh([DESC[i] for i in order], imp.importances_mean[order],
            xerr=imp.importances_std[order], color=C["obs"])
    ax.set_xlabel("drop in R$^2$ when shuffled"); ax.set_title("What the model uses")
    fig.tight_layout(); fig.savefig("figures/03_feature_importance.png"); plt.close(fig)
    pd.DataFrame({"feature": [DESC[i] for i in order[::-1]],
                  "importance": imp.importances_mean[order[::-1]].round(4)}
                 ).to_csv("data/feature_importance.csv", index=False)

    # 4. random vs scaffold split gap
    models = [m for m in res["st_gap"]["random"] if m in res["st_gap"]["scaffold"]]
    x = np.arange(len(models)); w = 0.38
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.bar(x - w/2, [res["st_gap"]["random"][m]["MAE"] for m in models], w,
           label="random split", color=C["obs"])
    ax.bar(x + w/2, [res["st_gap"]["scaffold"][m]["MAE"] for m in models], w,
           label="scaffold split", color=C["pred"])
    ax.set_xticks(x); ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=7)
    ax.set_ylabel("MAE (eV)"); ax.set_title("Random vs scaffold split: only a small gap here")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("figures/04_split_comparison.png"); plt.close(fig)

    # 5. worst predictions
    err = np.abs(p - y)
    worst = np.argsort(err)[-10:][::-1]
    smi = pd.read_csv("data/scaffolds.csv")["smiles"].values
    pd.DataFrame({"smiles": smi[worst], "true_eV": y[worst].round(3),
                  "pred_eV": p[worst].round(3), "abs_error_eV": err[worst].round(3)}
                 ).to_csv("data/worst_predictions.csv", index=False)
    print("figures written; worst error", err.max().round(3), "eV")

if __name__ == "__main__":
    main()
