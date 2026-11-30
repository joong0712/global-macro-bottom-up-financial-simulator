import numpy as np
from scipy.special import expit,logit
from research.k_swing.discovery_v26.parsimony_v419 import distill,predict_distill,noninferiority

def test_sparse_teacher():
    rng=np.random.default_rng(419);x=rng.uniform(-.5,.5,(110,100,12))
    e=np.ones(x.shape[:2],bool);p=expit(x[...,2]-1)
    teacher=expit(logit(p)+.4*x[...,0]-.3*x[...,1])
    models=distill(x,p,teacher,e,[str(i) for i in range(12)])
    assert set(models)=={3,6,9}
    assert {0,1}.issubset(models[3]["ids"])
    assert models[3]["teacher_mse"]<.001
    q=predict_distill(models[3],x,p,e)
    assert np.max(np.abs(logit(q)-logit(p)))<=.125001
    assert np.mean((q-expit(logit(p)+.25*(.4*x[...,0]-.3*x[...,1])))**2)<1e-6

def test_noninferiority_is_not_nonsignificance():
    a=np.zeros(120)
    assert noninferiority(a,.005)["p"]<.01
    assert noninferiority(a-.006,.005)["p"]==1.
    assert noninferiority(a[:99],.005)["p"]==1.
