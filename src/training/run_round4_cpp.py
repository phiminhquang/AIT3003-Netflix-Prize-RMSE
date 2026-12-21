"""Build full temporal SVD++ and select each rank's checkpoint using probe_val."""
import json
import tempfile
from pathlib import Path
import subprocess
import time
import numpy as np
from src.training.run_3090_suite import save_preds, save_history
from src.utils.tracking import record_experiment
from src.evaluation.metrics import rmse, mae


def main():
    data = Path("data/processed")
    def load(key):
        return np.load(data/(key+".npy"),mmap_mode="r")
    with tempfile.TemporaryDirectory(dir="checkpoints") as work:
        wd = Path(work)
        binary = wd/"full_time"
        subprocess.run(["g++","-std=c++17","-O3","-march=native","-fopenmp","src/models/full_time.cpp","-o",binary],check=True)
        for name,src,dtype in [("ptr","indptr","int64"),("movie","movies","int32"),
                               ("day","days","int32"),("rating","ratings","float32")]:
            load("train_user_"+src).astype(dtype,copy=False).tofile(wd/name)
        for name,src in [("qu","users"),("qm","movies"),("qd","days")]:
            np.concatenate([load(f"{s}_{src}") for s in ("val","test")]).astype("int32").tofile(wd/name)
        val = load("val_ratings").astype("float32")
        val.tofile(wd/"val")
        meta = json.loads((data/"metadata.json").read_text())
        for code,k,reg in [("E32a",200,0.035),("E32b",400,0.045)]:
            key=f"{code}_FullTimeSVDpp_K{k}"
            log=Path("logs")/(key+".log")
            t=time.perf_counter()
            (wd/"best.bin").unlink(missing_ok=True)
            with log.open("w") as f:
                subprocess.run([binary,wd,str(meta["n_users"]),str(meta["n_movies"]),str(k),"50","10","42",str(reg)],stdout=f,check=True)
            p=np.fromfile(wd/"best.bin",dtype="float32")
            assert len(p)==len(val)+len(load("test_users")) and np.isfinite(p).all()
            hist=[dict(epoch=int(i),val_rmse=float(r)) for i,r in (s.split() for s in log.read_text().splitlines())]
            save_history(key,hist)
            save_preds(key,p[:len(val)],p[len(val):])
            record_experiment(code,key,meta["split_protocol"],dict(K=k,reg=reg,epochs=50),
                              rmse(val,p[:len(val)]),mae(val,p[:len(val)]),time.perf_counter()-t,history=hist)
if __name__=="__main__":
    main()
