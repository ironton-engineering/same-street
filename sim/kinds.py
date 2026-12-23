"""Where the engine's distances are wrong, per kind of surface, seen from 8 m on: is it one scale, a scale per direction, each house by itself, its tilt, or edges?
CUDA_VISIBLE_DEVICES= neural/.venv/bin/python sim/kinds.py <folder with <scene>_dist.npz> scene ..."""
import sys; sys.path.insert(0,'sim'); import numpy as np, score, warnings; from pathlib import Path; warnings.simplefilter('ignore')
src=sys.argv[1]
for name in sys.argv[2:]:
    score.CITY=Path('sim/out')/name; t,ident,_=score.truth(0.); th=score.truth(8.)[0]
    f=np.load((f'sim/out/m2/{name}_dist.npz' if src=='m2' else f'{src}/{name}_dist.npz')); e=f['dist']; s=e.shape[0]//score.H; e=e[s//2::s,s//2::s].astype(float); d=score.dirs(); kind=ident//1000; eye=np.array([8,0,0.])
    ft=np.isfinite(t); P=np.where(ft,t,np.nan)[...,None]*d-eye; rP=np.linalg.norm(P,axis=-1); seen=score.shows(P,th)&(rP<60); have=seen&np.isfinite(e)&(e>0)
    L=np.where(have,np.log(e/t),np.nan); E=np.where(np.isfinite(e),e,np.nan)[...,None]*d-eye; off=np.degrees(np.arccos(np.clip((P*E).sum(-1)/rP/np.linalg.norm(E,axis=-1),-1,1)))
    off_of=lambda q: np.degrees(np.arccos(np.clip((P*(Q:=q[...,None]*d-eye)).sum(-1)/rP/np.linalg.norm(Q,axis=-1),-1,1)))
    big=np.isin(kind,(2,8,9,5)); g=np.nanmedian(L[big]); g0=np.nanmedian(L[(kind==1)&(t<15)])
    az=np.arange(score.W)//40; per=np.array([np.nanmedian(np.where(big[:,az==k],L[:,az==k],np.nan)) if (big&have)[:,az==k].any() else g for k in range(score.W//40)])[az]
    inst=np.zeros_like(L); slope=np.zeros_like(L); lost=L*0; ids=np.unique(ident[have&(kind!=1)])
    for n in ids:
        m=have&(ident==n)
        inst[m]=np.median(L[m])
        if m.sum()>200:
            y,x=np.nonzero(m); xx=(x-x[0]+score.W//2)%score.W; A=np.stack([xx-xx.mean(),y-y.mean(),np.ones(len(x))],1)/[100,100,1]; w=np.ones(len(x))
            for _ in range(4): c=np.linalg.lstsq(A*w[:,None],L[m]*w,rcond=None)[0]; r=L[m]-A@c; w=1/np.sqrt(np.maximum(np.abs(r),.01))
            slope[m]=A@c
        else: slope[m]=inst[m]
    # near a jump of the true distances (0.75 degree)
    big_j=np.zeros_like(ft); q=np.where(ft,t,1e3)
    for a in (0,1):
        for k in range(1,7): j=np.abs(np.log(q/np.roll(q,k,a)))>.15; big_j|=j|np.roll(j,-k,a)
    print(f'\n{name}: one scale for all walls {100*(np.exp(g)-1):+.1f}%, near ground {100*(np.exp(g0)-1):+.1f}%, scale by direction 10-90%: {100*(np.exp(np.percentile(per,10))-1):+.0f} to {100*(np.exp(np.percentile(per,90))-1):+.0f}%')
    print(f"{'kind':8}{'share':>7}{'lost':>6}{'wrong by':>9}{'median':>8}|{'off, deg':>9}{'<1.5':>6}|{'<1.5 deg when right: scale':>27}{'direction':>10}{'each thing':>11}{'+ its tilt':>11}|{'off edges':>10}")
    for n,ks in score.KIND.items():
        m0=seen&np.isin(kind,ks); m=have&m0
        if m.sum()<500: continue
        ok=lambda c,mm=m: 100*np.mean(off_of(e*np.exp(-c))[mm]<1.5)
        print(f"{n:8}{100*m0.sum()/(seen&(kind>0)).sum():6.0f}%{100*(m0&~have).sum()/m0.sum():5.0f}%{100*np.median(np.abs(L[m])):8.0f}%{100*np.median(L[m]):+7.0f}%|{np.median(off[m]):9.2f}{100*np.mean(off[m]<1.5):5.0f}%|{ok(g):26.0f}%{ok(per):9.0f}%{ok(inst) if n!='ground' else np.nan:10.0f}%{ok(slope) if n!='ground' else np.nan:10.0f}%|{100*np.mean(off[m&~big_j]<1.5):9.0f}%",flush=True)
