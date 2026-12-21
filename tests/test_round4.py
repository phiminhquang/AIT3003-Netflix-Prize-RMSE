from pathlib import Path
import subprocess
import numpy as np
import pytest


def test_cpp_learns_opposite_movie_preferences(tmp_path):
    source = Path(__file__).resolve().parents[1] / "src/models/full_time.cpp"
    assert source.exists(), "missing temporal trainer"
    binary = tmp_path / "trainer"
    subprocess.run(["g++","-O2","-fopenmp",source,"-o",binary],check=True)
    for key, data, dtype in [
        ("ptr",[0,80,160],"int64"), ("movie",[0,1]*80,"int32"),
        ("rating",[1,5]*40+[5,1]*40,"float32"),("day",[10,11]*80,"int32"),
        ("qu",[0,0,1,1],"int32"),("qm",[0,1,0,1],"int32"),("qd",[10,11,10,11],"int32"),
        ("val",[1,5,5,1],"float32")]:
        np.asarray(data,dtype=dtype).tofile(tmp_path/key)
    subprocess.run([binary,tmp_path,"2","2","8","50","1","42","0.035"],check=True)
    p = np.fromfile(tmp_path/"best.bin",dtype="float32")
    assert np.max(np.abs(p-[1,5,5,1])) < 1


def test_phase6_refuses_second_read(tmp_path):
    from src.training.phase6_guard import score_once
    labels = tmp_path/"labels.npy"
    np.save(labels,[1.,4.])
    pred = np.array([1.,3.])
    res = score_once(tmp_path,labels,pred)
    assert res["rmse"] == pytest.approx(0.5**0.5)
    labels.unlink()
    with pytest.raises(FileExistsError):
        score_once(tmp_path,labels,pred)


def test_nested_folds_exclude_both_scored_partitions():
    from src.ensemble.round4_stacking import nested_partitions
    outer_count = np.zeros(103,dtype=int)
    for train,outer,inner in nested_partitions(103):
        outer_count[outer] += 1
        inner_count=np.zeros(103,dtype=int)
        for fit,score in inner:
            assert len(np.intersect1d(outer,np.r_[fit,score]))==0
            assert len(np.intersect1d(fit,score))==0
            inner_count[score]+=1
        np.testing.assert_array_equal(np.flatnonzero(inner_count==1),np.sort(train))
    assert np.all(outer_count==1)


def test_shared_implicit_history_stays_stable(tmp_path):
    source = Path(__file__).resolve().parents[1] / "src/models/full_time.cpp"
    binary = tmp_path/"trainer"
    subprocess.run(["g++","-O2","-fopenmp",source,"-o",binary],check=True)
    n,m = 3000,100
    movies=np.tile(np.arange(m),n)
    users=np.repeat(np.arange(n),m)
    ratings=1+4*(movies%2)
    for name,a,dtype in [("ptr",np.arange(n+1)*m,"int64"),("movie",movies,"int32"),
        ("rating",ratings,"float32"),("day",movies,"int32"),("qu",users[::201],"int32"),
        ("qm",movies[::201],"int32"),("qd",movies[::201],"int32"),("val",ratings[::201],"float32")]:
        np.asarray(a,dtype=dtype).tofile(tmp_path/name)
    output=subprocess.check_output([binary,tmp_path,str(n),str(m),"16","10","2","42","0.035"],text=True)
    scores=np.array([float(line.split()[1]) for line in output.splitlines()])
    assert np.isfinite(scores).all() and scores[-1] < 0.2


def test_attention_ignores_queried_movie_rating():
    import torch
    from src.models.history_attention import HistoryAttention
    model=HistoryAttention(10,4)
    movie=torch.tensor([3,4])
    hist=torch.tensor([[3,7],[4,4]])
    residual=torch.tensor([[1.,2.],[-1.,2.]])
    changes=torch.tensor([[400.,0.],[100.,200.]])
    days=torch.zeros_like(hist)
    allowed=torch.ones_like(hist,dtype=torch.bool)
    with torch.no_grad():
        a=model(movie,hist,residual,days,allowed)
        b=model(movie,hist,residual+changes,days,allowed)
    assert torch.isfinite(a).all()
    torch.testing.assert_close(a,b)
    assert a[1].item()==0


def test_unlabeled_queries_work_without_labels(tmp_path):
    from src.preprocessing.dataset_loader import load_query
    for field, values in (("users",[12]),("movies",[3]),("days",[94])):
        np.save(tmp_path/f"test_{field}.npy",values)
    q=load_query("test",tmp_path)
    assert (q.users[0],q.movies[0],q.days[0])==(12,3,94)
    assert not hasattr(q,"ratings")


def test_cpu_xgboost_cannot_be_recorded_as_gpu():
    import xgboost
    from src.ensemble.round4_stacking import require_cuda_booster
    x=np.arange(32,dtype="float32").reshape(-1,1)
    model=xgboost.XGBRegressor(n_estimators=1,device="cpu").fit(x,x[:,0])
    with pytest.raises(RuntimeError,match="cpu"):
        require_cuda_booster(model)
