"""Nested cross-fitting. Fold labels are never used to select the model predicting them."""
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import torch
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from src.ensemble.super_stacking import _ResidualMetaMLP, build_rich_meta_features
from src.models.timesvdpp_v2 import _build_user_day_and_freq_index
from src.preprocessing.dataset_loader import load_metadata,load_split
from src.training.run_phase5_6_ensemble_eval import compute_train_stats

LEARNERS = ["Ridge","LightGBM","XGBoost_GPU","CatBoost_GPU","Residual_MetaMLP_GPU"]


def nested_partitions(n):
    indices=np.arange(n)
    folds=[va for _,va in KFold(5,shuffle=True,random_state=42).split(indices)]
    for outer in folds:
        train=np.setdiff1d(indices,outer)
        yield train,outer,[(np.setdiff1d(train,inner),inner) for inner in folds if inner is not outer]


def require_cuda_booster(model):
    config=json.loads(model.get_booster().save_config())
    backend=config["learner"]["generic_param"]["device"]
    if not backend.startswith("cuda"):
        raise RuntimeError(f"XGBoost selected {backend} despite requested CUDA")
    return backend


def fit_predict(x,y,z,n_base):
    # Ridge captures linear main effects. Trees learn context-dependent residuals.
    ridge=Ridge(alpha=50).fit(x[:,:n_base].astype("float64"),y)
    offset=ridge.predict(x[:,:n_base])
    base=ridge.predict(z[:,:n_base])
    preds=[base]
    trees=[
        LGBMRegressor(n_estimators=550,num_leaves=31,min_child_samples=250,learning_rate=.04,
                      reg_lambda=15,n_jobs=10,verbosity=-1,random_state=42),
        XGBRegressor(n_estimators=650,max_depth=6,learning_rate=.035,reg_lambda=20,
                     min_child_weight=140,subsample=.85,colsample_bytree=.85,device="cuda",tree_method="hist",n_jobs=8),
        CatBoostRegressor(iterations=800,depth=7,learning_rate=.045,l2_leaf_reg=15,
                          verbose=False,task_type="GPU",allow_writing_files=False,random_seed=42)]
    for model in trees:
        model.fit(x,y-offset)
        if isinstance(model,XGBRegressor):
            require_cuda_booster(model)
        preds.append(base+model.predict(z))
    scaler=StandardScaler().fit(x)
    dev=torch.device("cuda")
    torch.manual_seed(42)
    model=_ResidualMetaMLP(x.shape[1],n_base).to(dev)
    with torch.no_grad():
        model.lin_skip.weight.copy_(torch.as_tensor(ridge.coef_,device=dev).view(1,-1))
        model.lin_skip.bias.fill_(float(ridge.intercept_))
    opt=torch.optim.AdamW(model.parameters(),lr=.00075,weight_decay=.002)
    xs=torch.tensor(scaler.transform(x),device=dev)
    raw=torch.tensor(x[:,:n_base].copy(),device=dev)
    yt=torch.tensor(y,device=dev,dtype=torch.float32)
    epochs=16
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00003)
    for _ in range(epochs):
        for batch in torch.randperm(len(x),device=dev).split(4096):
            opt.zero_grad(set_to_none=True)
            loss=(model(xs[batch],raw[batch])-yt[batch]).square().mean()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    mlp=[]
    with torch.no_grad():
        for start in range(0,len(z),8192):
            b=z[start:start+8192]
            mlp.append(model(torch.tensor(scaler.transform(b),device=dev),torch.tensor(b[:,:n_base].copy(),device=dev)).cpu().numpy())
    return np.clip(np.column_stack([*preds,np.concatenate(mlp)]),1,5).astype("float32")


def weights(x,y):
    x=x.astype("float64")
    n=x.shape[1]
    # Small Gram system avoids repeated passes over 700k rows.
    g=x.T@x/len(x)
    b=x.T@y/len(x)
    opt=minimize(lambda w:.5*w@g@w-w@b,np.full(n,1/n),jac=lambda w:g@w-b,
                 bounds=[(0,1)]*n,constraints=[dict(type="eq",fun=lambda w:w.sum()-1)],
                 method="SLSQP",options=dict(ftol=1e-13,maxiter=150))
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def run(logger):
    root=Path("results")
    if (root/"phase6_opened.json").exists():
        raise FileExistsError("Phase 6 already opened")
    source=root/"predictions"
    keys=sorted(p.name[:-8] for p in source.glob("E*_val.npy") if not p.name.startswith(
        ("E26_Ridge","E27_LightGBM","E28_XGBoost","E29_CatBoost","E30_MetaMLP","E31_Super")))
    meta=load_metadata()
    stats=compute_train_stats(load_split("train",mmap=True),meta["n_users"],meta["n_movies"])
    data=Path("data/processed")
    _,ind,days,cnt,_,_=_build_user_day_and_freq_index(np.load(data/"train_user_indptr.npy"),np.load(data/"train_user_days.npy"))
    matrices=[]
    for split in ["val","test"]:
        preds={k:np.load(source/f"{k}_{split}.npy") for k in keys}
        probs={k:np.load(source/f"{k}_{split}_probs.npy") for k in keys if (source/f"{k}_val_probs.npy").exists()}
        query=[np.load(data/f"{split}_{c}.npy") for c in ["users","movies","days"]]
        x,features=build_rich_meta_features(preds,probs,*query,stats,ind,days,cnt)
        if not np.isfinite(x).all(): raise ValueError("Invalid meta feature values")
        matrices.append(x)
    x,z=matrices
    y=np.load(data/"val_ratings.npy").astype("float64")
    outer=list(nested_partitions(len(y)))
    folds=[p[1] for p in outer]
    # Each pair of held-out folds shares a fit, reducing nested CV to 15 fits.
    inner_oof=[np.full((len(y),5),np.nan,dtype="float32") for _ in folds]
    for i,j in combinations(range(5),2):
        logger.info("Nested fit excluding folds %d/%d",i,j)
        fit,score=outer[i][2][j-1]
        assert np.array_equal(score,folds[j])
        pair=np.r_[folds[i],score]
        p=fit_predict(x[fit],y[fit],x[pair],len(keys))
        inner_oof[i][score]=p[len(folds[i]):]
        inner_oof[j][folds[i]]=p[:len(folds[i])]
    oof=np.empty((len(y),5),dtype="float32")
    l3=np.empty(len(y),dtype="float32")
    test=np.zeros((len(z),5),dtype="float64")
    fold_weights=[]
    for i,(fit,score,_) in enumerate(outer):
        logger.info("Outer fold %d",i)
        p=fit_predict(x[fit],y[fit],np.concatenate([x[score],z]),len(keys))
        oof[score]=p[:len(score)]
        test+=p[len(score):]/5
        w=weights(inner_oof[i][fit],y[fit])
        l3[score]=oof[score]@w
        fold_weights.append(w.tolist())
    w=weights(oof,y)
    test_super=(test@w).astype("float32")
    out=root/"stacking_round4"
    out.mkdir(exist_ok=True)
    for i,key in enumerate(LEARNERS):
        np.save(out/f"{key}_val.npy",oof[:,i])
    np.save(out/"Super_val.npy",l3)
    np.save(out/"Super_test.npy",test_super)
    metrics={key:float(np.mean((y-oof[:,i])**2)**.5) for i,key in enumerate(LEARNERS)}
    metrics["Super"]=float(np.mean((y-l3)**2)**.5)
    manifest=dict(base_models=keys,features=features,validation=metrics,weights=dict(zip(LEARNERS,w)),fold_weights=fold_weights,
                  seed=42,outer_folds=5,inner_folds=4,query_rows=len(z))
    (root/"stacking_round4.json").write_text(json.dumps(manifest,indent=2))
    return test_super
