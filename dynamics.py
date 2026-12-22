import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from physics_model import load_sims

def batch(sims):
    n=max(len(t) for _,_,t,_ in sims)
    x=np.zeros((len(sims),len(sims[0][1]),n,2))
    t=np.full((len(sims),n),3)
    for i,(_,a,b,_) in enumerate(sims):
        x[i,:,:len(b)]=a
        t[i,:len(b)]=b
    return x,t,np.array([d for *_,d in sims])
