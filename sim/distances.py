"""measured/true distance per kind of thing and per palm. python sim/chk.py <out folder of measure.py> [scene]"""
import numpy as np, sys
sys.path.insert(0,'sim'); import score; name=sys.argv[2] if len(sys.argv)>2 else 'city'; score.CITY=score.CITY.parent/name
e=np.load(sys.argv[1]+f'/{name}_dist.npz')['dist'][1::2,1::2]; t,i,_=score.truth(0.0); k=i//1000
for n,ks in score.KIND.items():
    m=np.isin(k,ks)&np.isfinite(e)&np.isfinite(t)&(t<40); r=e[m]/t[m]; print(f"{n:7} measured/true distance: middle {np.median(r):.3f}, tenths {np.percentile(r,10):.3f} to {np.percentile(r,90):.3f}, taken for sky {100*np.isinf(e[np.isin(k,ks)&(t<40)]).mean():.1f}%")
for n in range(3001,3000+60):
    m=(i==n)&np.isfinite(e)
    if m.sum()>400: print(n, f"true {np.median(t[m]):.1f} m, measured {np.median(e[m]):.1f} m")
