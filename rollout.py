from dynamics import batch,load_sims,np,pd,savgol_filter

def pairs(p,t):
    b,i,j=np.where((t[:,:,None]<3)&(t[:,None,:]<3)&(~np.eye(t.shape[1],dtype=bool)))
    h=p[b,j]-p[b,i]
    r=np.sqrt((h*h).sum(1))
    m=r<3.2
    b,i,j=b[m],i[m],j[m]
    return b,i,t[b,i]*3+t[b,j],h[m],r[m]

K=np.array([0,.25,-.17,-.21,.11,.15,.19,-.13,.27])
def force(p,t):
    b,i,k,h,r=pairs(p,t)
    g=K[k]/(r*r+.105)*(r<2.65)
    a=-.004*(p-5)
    np.add.at(a,(b,i),h*g[:,None])
    a[:,:,1]-=1.6*np.exp((p[:,:,1]-10)*2.4)
    return a
