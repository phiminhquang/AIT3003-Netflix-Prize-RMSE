"""Consume the evaluation token before opening holdout labels."""
import hashlib
import json
import numpy as np


def score_once(outdir, labels, predictions):
    p = np.asarray(predictions)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("Invalid frozen prediction vector")
    with (outdir / "phase6_opened.json").open("x") as f:
        json.dump({"prediction_sha256":hashlib.sha256(p.tobytes()).hexdigest(),"rows":len(p)}, f)
    y = np.load(labels)
    if y.shape != p.shape:
        raise ValueError("Label/prediction alignment failed")
    err = y.astype(np.float64) - np.clip(p,1,5)
    by_rating = {}
    for r in range(1,6):
        e = err[y==r]
        if len(e):
            by_rating[r] = {"n":len(e),"rmse":float(np.sqrt(np.mean(e**2))),"mean_error":float(e.mean())}
    result = {"rmse":float(np.sqrt(np.mean(err**2))),"mae":float(np.abs(err).mean()),"n":len(y),"by_rating":by_rating}
    (outdir/"phase6_score.json").write_text(json.dumps(result,indent=2))
    return result
