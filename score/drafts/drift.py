import sys,glob,numpy as np
from PIL import Image
import colorsys
rows=[]
f=sorted(glob.glob(sys.argv[1]+"/kf_*.npz")); y0=None
for p in f:
    d=np.load(p); c=d["c2w"]; y=np.degrees(np.arctan2(c[1,2],c[0,2])); y0=y if y0 is None else y0
    a=d["rgb"].astype(np.float32)/255; own=d["own"]
    a=a[80:-80]; own=own[80:-80]
    mx,mn=a.max(-1),a.min(-1); sat=(mx-mn)/np.maximum(mx,1e-3); L=a@np.array([.299,.587,.114],np.float32)
    lap=np.abs(4*L[1:-1,1:-1]-L[:-2,1:-1]-L[2:,1:-1]-L[1:-1,:-2]-L[1:-1,2:]); g=mx-mn
    nonsky=(L<.75)
    k=own&nonsky; ki=k[1:-1,1:-1]
    rows.append((((y-y0+180)%360)-180,g[k].mean()*255,L[k].std()*255,lap[ki].mean()*255,(L[k]<.06).mean()*100))
print("yaw  colourfulness  contrast(sd)  fine-edge  %near-black   [new, non-sky pixels only]")
for r in sorted(rows): print("%+5.0f  %6.1f  %6.1f  %6.1f  %5.1f"%r)
