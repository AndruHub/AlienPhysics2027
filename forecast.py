from rollout import *
def initial(x,t,n):
    obs=x[:,30-n:30]
    p=savgol_filter(obs,5,2,axis=1)
    v=np.gradient(p,.1,axis=1)
    a=np.stack([force(s,t) for s in p.swapaxes(0,1)],1)-.11*v
    # Fit the terminal position and velocity after removing estimated curvature.
    off=np.zeros_like(obs)
    for i in range(n-2,0,-1):
        off[:,i-1]=2*off[:,i]-off[:,i+1]+.01*a[:,i]
    time=np.arange(1-n,1)*.1
    w=np.ones_like(obs)
    for j in range(1,n-1):
        bounce=((obs[:,j]<.065)|(obs[:,j]>9.935))&((obs[:,j]-obs[:,j-1])*(obs[:,j+1]-obs[:,j])<0)
        if j<=n-3:
            w[:,:j]=np.where(bounce[:,None],.001,w[:,:j])
    w/=w.sum(1,keepdims=True)
    time=time[None,:,None,None]
    dt=time-(w*time).sum(1,keepdims=True)
    v=(w*dt*(obs-off)).sum(1)/(w*dt**2).sum(1)
    pos=(w*(obs-off-v[:,None]*time)).sum(1)
    return pos,v

def predict(x,t,n=10,end=76,drag=.11,elastic=.9):
    p,v=initial(x,t,n)
    out={}
    for step in range(30,end):
        v+=.1*(force(p,t)-drag*v)
        p=p+.1*v
        v=np.where((p<0)|(p>10),-elastic*v,v)
        p=10-abs(10-abs(p))
        if step in [40,50,60,75,90,110]:
            out[step]=p
    return out
