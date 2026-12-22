import argparse
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from forecast import batch,load_sims,predict,force,np,pd,initial

def inputs(x,t):
    obs=x[:,:30]
    p=obs[:,29]
    f=force(p,t)
    v=(obs[:,29]-obs[:,24])*2
    old=(obs[:,24]-obs[:,19])*2
    prev=(obs[:,19]-obs[:,14])*2
    start=(obs[:,14]-obs[:,4])
    a=v-old
    F=force(obs[:,24],t)
    res=2*a-F+.11*old
    cols=[v,old,prev,start,a,old-prev,f,F,res,force(obs[:,19],t),force(obs[:,14],t)]
    for n in [5,8,12,20]:
        _,u=initial(obs,t,n)
        cols.extend([u,u-v])
    for n in [3,6,9,14,20,29]:
        cols.append((p-obs[:,29-n])*10/n)
    scalar=[t,np.linalg.norm(v,axis=-1),np.linalg.norm(res,axis=-1)]
    diff=p[:,None]-p[:,:,None]
    r=np.linalg.norm(diff,axis=-1)+20*((t[:,None,:]==3)|np.eye(t.shape[1],dtype=bool))
    for j in range(3):
        q=np.argsort(r,axis=2)[:,:,j]
        i=np.arange(len(t))[:,None]
        h=p[i,q]-p
        u=v[i,q]-v
        cols.extend([h,u])
        scalar.extend([t[i,q],np.linalg.norm(h,axis=-1),(h*u).sum(-1)])
    return cols,scalar

def data(sims,steps,short=False):
    x,t,d=batch(sims)
    if short:
        x=np.concatenate([np.repeat(x[:,:1],15,axis=1),x],axis=1)
    m=t<3
    cols,scalar=inputs(x,t)
    base=[predict(x,t,n,end=max(steps)+1) for n in (6,10,16)]
    out={}
    p=x[:,29]
    for step in steps:
        a,b,c=[z[step] for z in base]
        ref=.6*a+.3*b+.1*c
        extra=[a-p,b-p,c-p,a-c]
        features=[]
        for axis in (0,1):
            sign=np.sign(cols[0][...,axis]+1e-10)
            other=np.sign(cols[0][...,1-axis]+1e-10)
            z=[np.full_like(sign,axis),sign*axis,other*(1-axis),(p[...,axis]-5)*sign,(p[...,1-axis]-5)*other]
            for u in cols+extra:
                z.extend([u[...,axis]*sign,u[...,1-axis]*other])
            features.append(np.stack([u[m] for u in scalar+z],1))
        out[step]=(np.vstack(features),ref[m].T.flatten(),np.sign(cols[0][m].T.flatten()+1e-10),x[:,step][m].T.flatten() if step<x.shape[1] else None)
    return out

def run(submit):
    sims=load_sims('train')
    train=[s for s in sims if submit or s[-1]<96]
    test=load_sims('test') if submit else [s for s in sims if s[-1]>=96]
    steps=[40,50,60,75]
    target=steps+[90,110] if submit else steps
    A=data(train,steps)
    if submit:
        A.update(data(train,[90],short=True))
    B=data(test,target)
    values={}
    for step in target:
        q=min(90,step)
        X,r,sg,y=A[q]
        Z,b,sign,truth=B[step]
        if step<=90:
            model=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=19,min_samples_leaf=55,l2_regularization=2,random_state=42,early_stopping=False)
            model.fit(X,(y-r)*sg)
        correction=model.predict(Z)*sign
        if step>90:
            correction=.65*model.predict(B[90][0])*sign+.35*correction
        pred=np.clip(b+correction,0,10)
        if not submit:
            print(step,*[round(np.mean((truth-a)**2)**.5,5) for a in (b,pred)],flush=True)
        else:
            ids=[f'{sid}_p{i:02d}_s{step:03d}_{axis}' for axis in 'xy' for sid,_,typ,_ in test for i in range(len(typ))]
            values.update(zip(ids,pred,strict=True))
    if submit:
        df=pd.read_csv('alien-physics-data/sample_submission.csv')
        df['value']=df.id.map(values)
        assert df.value.between(0,10).all() and len(values)==len(df)
        df.to_csv('submission_v2.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--submit',action='store_true')
    with threadpool_limits(limits=4,user_api='openmp'):
        run(parser.parse_args().submit)
