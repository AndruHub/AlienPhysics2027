"""Train a shared correction for different prediction horizons."""
import argparse
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
from forecast import batch,load_sims,initial,force
from correct import data, HistGradientBoostingRegressor

def baseline(train,test):
    results=[]
    for short,steps in [(False,[40,50,60,75]),(True,[90])]:
        train_data=data(train,steps,short)
        test_data=data(test,steps,short)
        for step in steps:
            X,r,sg,y=train_data[step]
            Z,b,sign,truth=test_data[step]
            model=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=19,min_samples_leaf=55,l2_regularization=2,random_state=42,early_stopping=False)
            model.fit(X,(y-r)*sg)
            results.append(np.clip(b+model.predict(Z)*sign,0,10).reshape(2,-1).T.ravel())
    return np.array(results)

def norm(x):
    return np.sqrt(np.sum(x*x,axis=-1))

def simulate(p,v,t,steps,drag=.11):
    out={}
    for i in range(1,max(steps)+1):
        v=v+.1*(force(p,t)-drag*v)
        p=p+.1*v
        v=np.where((p<0)|(p>10),-.9*v,v)
        p=10-abs(10-abs(p))
        if i in steps:
            out[i]=p
    return out

def samples(x,t,end,steps):
    obs=x[:,max(0,end-29):end+1]
    obs=np.pad(obs,((0,0),(30-obs.shape[1],0),(0,0),(0,0)),mode='edge')
    m=t<3
    p=obs[:,-1]
    vel=[(obs[:,-1-i]-obs[:,-6-i])*2 for i in (0,5,10,15,20)]
    v=vel[0]
    f=[force(obs[:,-1-i],t) for i in (0,5,10,15)]
    states=[initial(obs,t,n) for n in (6,10,15)]
    paths=[simulate(a,b,t,steps) for a,b in states]
    vectors=[*vel,*f,*[b for a,b in states]]
    scalars=[t,norm(v)]
    for j in range(3):
        a=(vel[j]-vel[j+1])*2
        residual=a+.11*(vel[j]+vel[j+1])/2-f[j+1]
        vectors.extend([a,residual])
        scalars.extend([norm(residual),np.sum(residual*vel[j],-1)])
    vectors.extend([(obs[:,-1]-obs[:,-4])/.3,states[0][1]-states[1][1]])
    h=p[:,None]-p[:,:,None]
    r=norm(h)+20*((t[:,None,:]==3)|np.eye(t.shape[1],dtype=bool))
    near=np.argsort(r,axis=2)
    for j in range(2):
        i=np.arange(len(t))[:,None]
        q=near[:,:,j]
        delta=p[i,q]-p
        dv=v[i,q]-v
        radius=norm(delta)
        vectors.extend([delta,dv,delta/(.1+radius[...,None]**2)])
        scalars.extend([t[i,q],radius,(delta*dv).sum(-1)/(.1+radius)])
    sign=np.where(v[m]>=0,1.,-1.)
    def matrix(vs):
        u=np.stack([a[m] for a in vs],-1)*sign[...,None]
        return np.concatenate([u,u[:,::-1]],axis=-1).reshape(len(u)*2,-1)
    cols=np.repeat(np.stack([z[m] for z in scalars],1),2,axis=0)
    fixed=np.c_[cols,matrix([p-5,*vectors]),np.tile([0,1],len(sign)),np.repeat(sign[:,1],2)]
    for step in steps:
        a,b,c=[path[step] for path in paths]
        ref=.6*a+.3*b+.1*c
        extra=matrix([(a-p)*10/step,(b-p)*10/step,(c-p)*10/step])
        X=np.c_[fixed,extra,np.full(len(fixed),min(step,65))]
        base=ref[m].ravel()
        scale=sign.ravel()*step/40
        truth=x[:,end+step][m].ravel() if end+step<x.shape[1] else None
        yield X,base,scale,truth

def run(submit):
    sims=load_sims('train')
    train=[s for s in sims if submit or s[-1]<96]
    test=load_sims('test') if submit else [s for s in sims if s[-1]>=96]
    x,t,_=batch(train)
    rows=[]
    for end in [14,20,29,39,49]:
        steps=[k for k in [11,21,31,46,55,60,65] if k+end<80]
        for X,b,sg,y in samples(x,t,end,steps):
            rows.append(np.c_[X,(y-b)/sg].astype('f'))
    arr=np.vstack(rows)
    del rows
    X=arr[:,:-1]
    mu=X.mean(0,dtype=float)
    std=X.std(0,dtype=float)+.001
    def normalize(z):
        return np.clip((z-mu)/std,-5,5).astype('f')
    X=normalize(X)
    y=arr[:,-1]*3
    x,t,_=batch(test)
    steps=[11,21,31,46]+([61,81] if submit else [])
    checks=list(samples(x,t,29,steps))
    if not submit:
        checks.extend(samples(x,t,14,[61]))
        old=baseline(train,test)
        print('previous',np.sqrt(np.mean((old-np.array([c[3] for c in checks]))**2,1)),flush=True)
    Z=np.vstack([normalize(z) for z,*_ in checks])
    preds=[]
    for seed in range(2):
        model=MLPRegressor(hidden_layer_sizes=(96,64,32),batch_size=1024,random_state=seed,learning_rate_init=.002)
        for epoch in range(10):
            model.partial_fit(X,y)
            if epoch in [4,6,8,9]:
                pred=model.predict(Z).reshape(len(checks),-1)/3
                preds.append(pred)
                if not submit:
                    print(seed,epoch,metrics(checks,pred),flush=True)
    result=np.mean(preds,axis=0)
    if not submit:
        print('ensemble',metrics(checks,result))
        y=np.array([c[3] for c in checks])
        new=np.array([np.clip(b+sg*u,0,10) for (_,b,sg,_),u in zip(checks,result)])
        for w in [.35,.55,.75]:
            print(w,np.sqrt(np.mean((w*new+(1-w)*old-y)**2,axis=1)))
        return
    values={}
    for step,(_,b,sg,_),u in zip(steps,checks,result):
        ids=[f'{sid}_p{i:02d}_s{step+29:03d}_{axis}' for sid,_,typ,_ in test for i in range(len(typ)) for axis in 'xy']
        values.update(zip(ids,np.clip(b+sg*u,0,10),strict=True))
    df=pd.read_csv('alien-physics-data/sample_submission.csv')
    df['value']=df.id.map(values)
    old=pd.read_csv('submission_v2.csv')
    assert old.id.equals(df.id)
    df['value']=.55*df.value+.45*old.value
    assert df.value.between(0,10).all() and len(values)==len(df)
    df.to_csv('submission_v3.csv',index=False)

def metrics(checks,preds):
    return np.array([np.mean((np.clip(b+sg*u,0,10)-y)**2)**.5 for (_,b,sg,y),u in zip(checks,preds)]).round(5)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--submit',action='store_true')
    with threadpool_limits(limits=1):
        run(parser.parse_args().submit)
