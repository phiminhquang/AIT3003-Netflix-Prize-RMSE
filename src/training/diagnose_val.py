"""Round 4 entry diagnostic. Reads only validation arrays."""
from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from lightgbm import LGBMRegressor


def main():
    pred = Path("results/predictions")
    files = sorted(pred.glob("E*_val.npy"))
    keys = [p.name.removesuffix("_val.npy") for p in files]
    assert any(k.startswith("E09_") for k in keys)
    y = np.load("data/processed/val_ratings.npy").astype(np.float64)
    x = np.column_stack([np.load(f) for f in files]).astype(np.float64)
    assert x.shape == (704198, len(keys)) and np.isfinite(x).all()
    def score(p):
        return float(np.sqrt(np.mean((y - np.clip(p, 1, 5))**2)))
    scores = {k: score(x[:,i]) for i,k in enumerate(keys)}
    out = {"single": scores, "n": len(y), "folds": 5, "seed": 42}
    for name in ["ridge", "lightgbm"]:
        oof = np.empty_like(y)
        weights = []
        for tr, va in KFold(5,shuffle=True,random_state=42).split(y):
            if name == "ridge":
                model = Ridge(alpha=50)
            else:
                model = LGBMRegressor(n_estimators=350, learning_rate=0.05, num_leaves=31,
                                      n_jobs=10, verbosity=-1, random_state=42)
            model.fit(x[tr], y[tr])
            oof[va] = model.predict(x[va])
            if name == "ridge":
                weights.append(model.coef_)
        out[name] = score(oof)
        print(name, out[name], flush=True)
        if weights:
            out["ridge_coef"] = dict(zip(keys,np.mean(weights,axis=0)))
        Path("results/diagnostic_val.json").write_text(json.dumps(out,indent=2))

if __name__ == "__main__":
    main()
