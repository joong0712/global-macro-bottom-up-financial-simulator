import numpy as np
from research.k_swing.discovery_v26.nonlinear_v44 import PAIRS,products,fit_two_tree,predict_two_tree,joint_day,paired_brier

def test_products_and_joint_controls():
    names=list(dict.fromkeys(k for pair in PAIRS for k in pair))
    rng=np.random.default_rng(44)
    x=rng.uniform(-.5,.5,(3,150,len(names)))
    z=products(x,names)
    assert z.shape==(3,150,8)
    np.testing.assert_allclose(z[:,:,0],x[:,:,names.index("L01")]*x[:,:,names.index("shock")])
    a,b=rng.uniform(-.5,.5,(2,1000));v,q=rng.random((2,1000))
    y=(a*b>0).astype(float)
    cells,effect=joint_day(a,b,y,v,q,np.ones(len(y),bool),True)
    assert cells[:,0].sum()==len(y) and cells[:,1].sum()==y.sum()
    assert effect>.6

def test_trees_and_brier():
    rng=np.random.default_rng(44)
    x=rng.normal(size=(105,120,3))
    z=x[:,:,0];y=np.where(z>.5,2,np.where(z<-.5,0,1)).astype(float)
    e=np.ones(y.shape,bool)
    for depth in (1,4):
        m=fit_two_tree(x[:100],y[:100],e[:100],depth)
        s,p,u=predict_two_tree(m,x[100:],e[100:])
        np.testing.assert_allclose(p.sum(-1),1)
        np.testing.assert_allclose(s["E"],p[...,2]-p[...,0])
        assert paired_brier(p,p,y[100:],e[100:])["delta"]==0
        assert paired_brier(u,u,y[100:],e[100:],conditional=True)["delta"]==0
        assert np.corrcoef(s["D"].ravel(),z[100:].ravel())[0,1]>.5
        ee=e[100:].copy();ee[0,0]=False
        assert np.isnan(predict_two_tree(m,x[100:],ee)[1][0,0]).all()
