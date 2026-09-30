"""Task 19 -- the nested rejection ladder. The three rules are applied in order
(locality, then cap, then water: see FINDINGS 20g), so each fraction is conditional on
the previous rule having passed."""
import numpy as np, pandas as pd, sys, time
sys.path.insert(0,'/bigtemp/rnx2bc/spatial-wm/src')
from sklearn.neighbors import BallTree
from swm.cities import _radians_latlon, EARTH_R_KM
from swm.geo import pairwise_haversine_km
from swm.wetmatrix import WetMatrix
from pathlib import Path
ROOT=Path('/bigtemp/rnx2bc/spatial-wm')
df=pd.read_parquet(ROOT/'data/cache/cities_cities15000_wdedup_pop250000.parquet')
V=len(df); latlon=df[['lat','lon']].to_numpy(float); ll=_radians_latlon(df)
tree=BallTree(ll,metric='haversine')
GC=pairwise_haversine_km(latlon).astype(np.float32)
WET=WetMatrix(np.load(ROOT/'runs/aug19/wetmat_pop250k_wd_full.npz')['wet_max'],
              latlon[:,0],latlon[:,1],ROOT/'data/raw',ROOT/'data/cache')
W=np.load(ROOT/'runs/aug21/windows_r3000_c4.npz'); POOL,S,OFF=W['pool'],W['s'],W['offset']

def knn_union(gc,k):
    n=len(gc); d=gc.copy(); np.fill_diagonal(d,np.inf)
    kk=min(k,n-1); idx=np.argpartition(d,kk-1,axis=1)[:,:kk]
    m=np.zeros((n,n),bool); m[np.arange(n)[:,None],idx]=True
    return m|m.T

ARMS=[("current corpus n[20,50] r[1.5k,6k]",20,50,1500.,6000.,'median',3.0),
      ("n[20,50] r3000 median a3",20,50,3000.,0.,'median',3.0),
      ("n=50  r3000 winlocal",50,0,3000.,0.,'winlocal',3.801),
      ("n=100 r3000 winlocal",100,0,3000.,0.,'winlocal',3.801),
      ("n=150 r3000 winlocal",150,0,3000.,0.,'winlocal',3.801),
      ("n=250 r3000 winlocal",250,0,3000.,0.,'winlocal',3.801),
      ("n=250 r3000 median a3",250,0,3000.,0.,'median',3.0),
      ("n=250 r3000 uncapped",250,0,3000.,0.,'none',0.)]
print(f"{'arm':38s}{'pairs':>12s}{'rej by k':>10s}{'rej by cap':>12s}"
      f"{'rej by water':>14s}{'admitted':>10s}")
for name,n0,n1,r0,r1,mode,alpha in ARMS:
    rng=np.random.default_rng(31337); tot=loc=cap=wat=0; done=0
    while done<3000:
        c=int(rng.integers(V))
        r=r0 if r1<=0 else float(np.exp(rng.uniform(np.log(r0),np.log(r1))))
        pool=(POOL[OFF[c]:OFF[c+1]] if (mode=='winlocal' and r1<=0)
              else tree.query_radius(ll[c:c+1],r=r/EARTH_R_KM)[0])
        if len(pool)<20: continue
        done+=1
        n=n0 if n1<=0 else int(rng.integers(n0,n1+1)); n=min(n,len(pool))
        rows=np.sort(rng.choice(pool,size=n,replace=False))
        gc=GC[np.ix_(rows,rows)].astype(np.float64)
        L=knn_union(gc,6); np.fill_diagonal(L,False)
        if mode=='none': capm=np.full((n,n),np.inf)
        elif mode=='median':
            d=gc.copy(); np.fill_diagonal(d,np.inf)
            capm=np.full((n,n),alpha*float(np.median(d.min(axis=1))))
        else:
            ps=S[OFF[c]:OFF[c+1]]; s=ps[np.searchsorted(pool,rows)].astype(float)
            capm=alpha*np.maximum(s[:,None],s[None,:])
        C=L&(gc<=capm); np.fill_diagonal(C,False); C&=C.T
        wet=WET.submatrix(rows,C); A=C&(wet<=50.)
        tot+=n*(n-1)//2; loc+=int(L.sum()//2); cap+=int(C.sum()//2); wat+=int(A.sum()//2)
    print(f"{name:38s}{tot:>12,}{1-loc/tot:>9.1%}{1-cap/loc:>12.2%}"
          f"{1-wat/cap:>14.2%}{wat/tot:>10.2%}")
