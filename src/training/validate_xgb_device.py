"""GPU-only validation replication. Never reads holdout coordinates or labels."""
import json
from pathlib import Path
import numpy as np
import xgboost
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from src.ensemble.super_stacking import build_rich_meta_features
from src.models.timesvdpp_v2 import _build_user_day_and_freq_index
from src.preprocessing.dataset_loader import load_metadata,load_split
from src.training.run_phase5_6_ensemble_eval import compute_train_stats


def device(model):
    return json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]


def main():
    params=dict(n_estimators=650,max_depth=6,learning_rate=.035,reg_lambda=20,min_child_weight=140,
                subsample=.85,colsample_bytree=.85,device="cuda",tree_method="hist",n_jobs=8)
    synthetic=np.arange(100,dtype="float32").reshape(-1,1)
    probe=xgboost.XGBRegressor(**(params|{"n_estimators":1})).fit(synthetic,synthetic[:,0])
    if not device(probe).startswith("cuda"):
        raise RuntimeError("XGBoost failed GPU preflight: "+device(probe))
    r=Path("results")
    keys=json.loads((r/"stacking_round4.json").read_text())["base_models"]
    data=Path("data/processed")
    val=load_split("val")
    meta=load_metadata()
    stats=compute_train_stats(load_split("train",mmap=True),meta["n_users"],meta["n_movies"])
    _,ind,days,cnt,_,_=_build_user_day_and_freq_index(np.load(data/"train_user_indptr.npy"),np.load(data/"train_user_days.npy"))
    pred=r/"predictions"
    x,features=build_rich_meta_features({k:np.load(pred/f"{k}_val.npy") for k in keys},
        {k:np.load(pred/f"{k}_val_probs.npy") for k in keys if (pred/f"{k}_val_probs.npy").exists()},
        val.users,val.movies,val.days,stats,ind,days,cnt)
    y=val.ratings.astype("float64")
    oof=np.empty(len(y))
    devices=[]
    for tr,va in KFold(5,shuffle=True,random_state=42).split(y):
        bx=x[tr,:len(keys)].astype("float64")
        ridge=Ridge(alpha=50).fit(bx,y[tr])
        model=xgboost.XGBRegressor(**params).fit(x[tr],y[tr]-ridge.predict(bx))
        devices.append(device(model))
        assert devices[-1].startswith("cuda")
        oof[va]=np.clip(ridge.predict(x[va,:len(keys)])+model.predict(x[va]),1,5)
    report=dict(rmse=float(np.mean((y-oof)**2)**.5),fold_devices=devices,
                version=xgboost.__version__,rows=len(y),features=len(features),scope="validation_only")
    (r/"xgboost_gpu_validation.json").write_text(json.dumps(report,indent=2))
    print(report)
if __name__=="__main__":
    main()
