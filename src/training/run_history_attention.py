"""Train attention on sampled histories; predict by averaging fixed-seed samples."""
import time
from pathlib import Path
import numpy as np
import torch
from src.evaluation.metrics import rmse,mae
from src.models.history_attention import HistoryAttention
from src.training.run_3090_suite import save_history,save_preds
from src.utils.tracking import get_logger,record_experiment


def main():
    t=time.perf_counter()
    logger=get_logger("attention",Path("logs/history_attention.log"))
    torch.manual_seed(42)
    def tensor(key):
        return torch.from_numpy(np.load(Path("data/processed")/(key+".npy"))).cuda()
    ptr=tensor("train_user_indptr").long()
    movies=tensor("train_user_movies").int()
    days=tensor("train_user_days").int()
    ratings=tensor("train_user_ratings").float()
    bias=np.load("checkpoints/E04_BaselineBias_3090.npz")
    bu=torch.from_numpy(bias["b_u"]).cuda()
    bi=torch.from_numpy(bias["b_i"]).cuda()
    mu=float(bias["mu"])
    users=torch.arange(len(ptr)-1,device="cuda",dtype=torch.int32).repeat_interleave(ptr.diff())
    model=HistoryAttention(len(bi)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.003)
    def predict(u,m,d,count,generator=None):
        begin=ptr[u]
        n=ptr[u+1]-begin
        uniform=torch.rand((len(u),count),device="cuda",generator=generator)
        idx=(begin[:,None]+(uniform*n[:,None]).long()).clamp_max(len(movies)-1)
        other=movies[idx]
        residual=ratings[idx]-mu-bu[u,None]-bi[other]
        delta=days[idx]-d[:,None]
        return mu+bu[u]+bi[m]+model(m,other,residual,delta,(n>0)[:,None])
    @torch.no_grad()
    def evaluate(split):
        u,m,d=[tensor(split+"_"+s).int() for s in ["users","movies","days"]]
        generator=torch.Generator(device="cuda").manual_seed(73)
        out=[]
        for pos in range(0,len(u),4096):
            sl=slice(pos,pos+4096)
            pred=sum(predict(u[sl],m[sl],d[sl],48,generator) for _ in range(4))*.25
            out.append(pred.cpu().numpy())
        return np.concatenate(out)
    val=np.load("data/processed/val_ratings.npy")
    key="E33_HistoryAttention"
    best=float("inf")
    history=[]
    for epoch in range(1,6):
        start=time.perf_counter()
        for ids in torch.randperm(len(users),device="cuda").split(16384):
            p=predict(users[ids],movies[ids],days[ids],24)
            loss=(p-ratings[ids]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        vp=evaluate("val")
        s=rmse(val,vp)
        history.append(dict(epoch=epoch,val_rmse=s,epoch_sec=time.perf_counter()-start))
        logger.info("epoch %d validation %.6f",epoch,s)
        if s<best:
            best=s
            torch.save(model.state_dict(),Path("checkpoints")/(key+".pt"))
            best_vp=vp
        opt.param_groups[0]["lr"]*=.67
    model.load_state_dict(torch.load(Path("checkpoints")/(key+".pt")))
    save_preds(key,best_vp,evaluate("test"))
    save_history(key,history)
    record_experiment("E33",key,"official_probe_50_50_val_test_seed42",dict(heads=4,dim=32,train_samples=24,epochs=5),
                      best,mae(val,best_vp),time.perf_counter()-t,history=history)
if __name__=="__main__":
    main()
