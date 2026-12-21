"""Bayesian factorization of two-stage temporal residuals. Query IDs are unlabeled."""
from pathlib import Path
import time
import numpy as np
from src.models.gpu_bpmf_and_tals import GPUBPMF, TemporalBiasModel
from src.preprocessing.dataset_loader import load_train_movie_csr, load_train_user_csr, load_split
from src.training.run_3090_suite import save_preds, save_history
from src.evaluation.metrics import rmse, mae
from src.utils.tracking import get_logger, record_experiment


def main():
    logger = get_logger("bpmf_round4", Path("logs/bpmf_round4.log"))
    va = load_split("val")
    query = [np.load(Path("data/processed") / f"test_{c}.npy") for c in ("users","movies","days")]
    u = load_train_user_csr()
    m = load_train_movie_csr()
    dims = len(u.indptr)-1, len(m.indptr)-1
    bias = TemporalBiasModel(*dims, n_bins=50, n_freq_bins=9, n_epochs=25)
    bias.fit(u.indptr,u.indices,u.ratings,u.days,va.users,va.movies,va.ratings,va.days,logger)
    val_bias = bias.predict(va.users,va.movies,va.days)
    query_bias = bias.predict(*query)
    def residuals(csr, by_user):
        ids = np.repeat(np.arange(len(csr.indptr)-1,dtype=np.int32),np.diff(csr.indptr))
        users, movies = (ids,csr.indices) if by_user else (csr.indices,ids)
        return csr.ratings - bias.predict(users,movies,csr.days)
    ur, mr = residuals(u,True), residuals(m,False)
    for exp, k, alpha, seed in [("E27c",200,2.0,42),("E27d",300,2.5,123)]:
        key = f"{exp}_GPU_BPMF_K{k}"
        logger.info("Starting %s", key)
        t = time.perf_counter()
        model = GPUBPMF(*dims,n_factors=k,alpha_obs=alpha,burn_in=15,n_samples=60,seed=seed)
        vp,tp = model.fit_and_predict(u.indptr,u.indices,ur,m.indptr,m.indices,mr,
                                     va.users,va.movies,va.ratings,val_bias,*query[:2],query_bias,logger)
        save_history(key,model.history)
        save_preds(key,vp,tp)
        record_experiment(exp,key,"official_probe_50_50_val_test_seed42",
                          dict(K=k,alpha=alpha,burn_in=15,samples=60,seed=seed,bias_epochs=25),
                          rmse(va.ratings,vp),mae(va.ratings,vp),time.perf_counter()-t,history=model.history)
        logger.info("Finished %s validation %.6f",key,rmse(va.ratings,vp))

if __name__ == "__main__":
    main()
