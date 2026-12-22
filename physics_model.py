import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.linear_model import Ridge

TYPES = {'A': 0, 'B': 1, 'C': 2}
CENTERS = np.linspace(0.3, 5, 16)
WIDTH = 0.32

def load_sims(name):
    df = pd.read_csv(f'alien-physics-data/{name}.csv')
    days = pd.read_csv('alien-physics-data/simulations.csv').set_index('sim_id').day
    sims = []
    for sid, g in df.groupby('sim_id', sort=True):
        g = g.sort_values(['step','particle_id'])
        n = g.particle_id.nunique()
        xy = g[['x','y']].to_numpy().reshape(-1,n,2)
        types = g.type.iloc[:n].map(TYPES).to_numpy()
        sims.append((sid, xy, types, int(days.get(sid, 120))))
    return sims

def features(pos, vel, types, day):
    # Arrays have shape (time, particle, coordinate).
    t, n, _ = pos.shape
    delta = pos[:,None,:,:] - pos[:,:,None,:]
    dist = np.linalg.norm(delta, axis=-1)
    unit = delta / np.maximum(dist[...,None], 1e-8)
    radial = np.exp(-0.5*((dist[...,None]-CENTERS)/WIDTH)**2)
    radial *= (1-np.eye(n))[None,:,:,None]
    blocks = []
    for a in range(3):
        for b in range(3):
            mask = ((types[:,None]==a)&(types[None,:]==b))[None,:,:,None,None]
            block = (radial[...,None]*unit[:,:,:,None,:]*mask).sum(axis=2)
            blocks.append(block)
    force = np.concatenate(blocks, axis=2)  # time, particle, basis, xy
    force = np.moveaxis(force, -1, -2)  # time, particle, xy, basis
    drag = vel[:,:,:,None] * np.eye(3)[types][None,:,None,:]
    return np.concatenate([force, drag],axis=-1).reshape(-1,force.shape[-1]+3)

def fit(sims):
    dim = 9*len(CENTERS)+3
    xtx, xty = np.zeros((dim,dim)), np.zeros(dim)
    for sid, xy, typ, day in sims:
        p = savgol_filter(xy, 9, 3, axis=0)
        v = savgol_filter(xy, 9, 3, deriv=1, axis=0)
        a = savgol_filter(xy, 9, 3, deriv=2, axis=0)
        sl = slice(5,-5)
        x = features(p[sl],v[sl],typ,day)
        y = a[sl].reshape(-1)
        xtx += x.T @ x
        xty += x.T @ y
    model = Ridge(alpha=1.0, fit_intercept=False)
    model.coef_ = np.linalg.solve(xtx + np.eye(dim), xty)
    return model

def predict(model, xy, typ, day, horizon=111):
    p = savgol_filter(xy[:30], 9, 3, axis=0)[-1].copy()
    v = savgol_filter(xy[:30], 9, 3, deriv=1, axis=0)[-1].copy()
    out = list(xy[:30])
    for step in range(30,horizon):
        acc = (features(p[None],v[None],typ,day) @ model.coef_).reshape(-1,2)
        v += acc
        p = p + v
        low, high = p < 0, p > 10
        p = np.where(low,-p,np.where(high,20-p,p))
        v = np.where(low|high,-v,v)
        out.append(p.copy())
    return np.asarray(out)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    sims = load_sims('train')
    if args.submit:
        model = fit(sims)
        predictions = {}
        for sid, xy, typ, day in load_sims('test'):
            pred = predict(model,xy,typ,day)
            for step in [40,50,60,75,90,110]:
                for pid in range(len(typ)):
                    for axis, value in zip('xy',pred[step,pid]):
                        predictions[f'{sid}_p{pid:02d}_s{step:03d}_{axis}'] = value
        sample = pd.read_csv('alien-physics-data/sample_submission.csv')
        sample['value'] = sample.id.map(predictions)
        assert sample.value.notna().all() and len(sample) == len(predictions)
        sample.to_csv('submission.csv',index=False)
        print('Saved submission.csv',len(sample))
        raise SystemExit
    model = fit(sims[:1200])
    errs = []
    for _, xy, typ, day in sims[1200:]:
        pred = predict(model,xy,typ,day,horizon=80)
        errs.append([np.mean((pred[s]-xy[s])**2) for s in [40,50,60,75]])
    print('RMSE at 40,50,60,75:',np.sqrt(np.mean(errs,axis=0)))
    print('Drag:',model.coef_[-3:])
