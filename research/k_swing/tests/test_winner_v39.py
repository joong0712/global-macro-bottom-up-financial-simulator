import numpy as np
from research.k_swing.discovery_v26.winner_v39 import event_labels,matched,event_metrics

def test_events():
    n=45;op=np.ones((n,2))*100
    cl=op.copy();cl[:,0]=100*1.025**np.arange(n)
    op[1:,0]=cl[:-1,0];base=op.copy()
    e=np.ones(op.shape,bool);years=np.full(n,2020)
    y,g=event_labels(op,cl,op,base,e,years,"surge")
    assert y[0,0]==1 and y[0,1]==0
    y,g=event_labels(op,cl,op,base,e,years,"trend")
    assert y[0,0]==1 and y[0,1]==0
    cl[3,0]=np.nan
    assert np.isnan(event_labels(op,cl,op,base,e,years,"surge")[0][0,0])
    years[10:]=2021
    assert np.isnan(event_labels(op,cl,op,base,e,years,"trend")[0][0,1])

def test_matched_and_constant():
    n=180;e=np.ones(n,bool)
    event=np.tile([0.,1.],90);vol=np.repeat([.1,.5,.9],60);turn=np.tile(np.repeat([.1,.5,.9],20),3)
    x=np.column_stack([event,vol]);raw=event[:,None]
    a=matched(x,raw,event,vol,turn,e)
    assert a["matched_events"]==90
    np.testing.assert_allclose(a["diff"],[1,0])
    y=event[None,:];ee=e[None,:]
    assert event_metrics(np.ones_like(y),y,y,y,ee)["days"]==0
