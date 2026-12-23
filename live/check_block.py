"""The scout's walk through a street folder on the processor: does the player get everywhere?  python live/check_block.py <street folder> [rooms] [streets]   -> prints it, draws <street folder>/plan.jpg"""
import sys, glob, json, math, types; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from world.emergent import EmergentWorld
from live.reach import limit
from live.scout import Scout
src, rooms, streets = sys.argv[1], "rooms" in sys.argv, "streets" in sys.argv; torch.set_num_threads(6)
class K: pass
fr=[]
for f in sorted(glob.glob(src+"/mem/kf_*.npz")):
    d=np.load(f); k=K(); k.rgb=torch.from_numpy(d["rgb"]); k.depth=torch.from_numpy(d["depth"]).float(); k.c2w=torch.from_numpy(d["c2w"]).float(); k.K=torch.from_numpy(d["K"]).float(); k.own=torch.from_numpy(d["own"]) if "own" in d else torch.ones_like(k.depth,dtype=torch.bool)
    m=json.loads(str(d["meta"])); k.zone,k.spot,k.state,k.prompt=m.get("zone"),m.get("spot"),m.get("state") or {},m.get("prompt",""); fr.append(k)
mem=types.SimpleNamespace(frames=fr, edits={}, render=lambda *a,**k: None, invalidate=lambda *a,**k: None)
spec=Path(src)/"spec.txt"; spec=spec.read_text().strip() if spec.exists() else "coral_mile"
w=EmergentWorld.from_spec("specs/"+spec,device="cpu",memory=mem); w.hydrate_from_memory(snap_player_to_first=True); w.WALK_SPEED=1.4; w.add_doors(json.load(open(src+"/doors.json")))
for a in w.affordances.items.values(): print(a.state_key, np.round(a.center,2), np.round(a.normal,2), a.source_room, a.target_room, "leaf", np.round(a.leaf,2).tolist() if a.leaf else None)
places=[(*q["pos"][:2], q["zone"]) for q in json.load(open(src+"/spots.json"))]
held=limit(w, places)
s=Scout(types.SimpleNamespace(w=w), places, rooms=rooms, streets=streets); path=[]; n=0
print("start", np.round(w.player.pos,2), "yaw", round(math.degrees(w.player.yaw)))
last,was=None,0
for f,turn,use in s.run():
    n+=1
    if n>(900 if not streets else 2500): print("too long"); break
    for i in range(8): w.step(dict(forward=f, yaw_delta=math.radians(turn)/8, interact=use and i==0),1/24)
    path.append((w.player.pos[0],w.player.pos[1],w.player.room_id or 0))
    if len(s.missed)>was: was=len(s.missed); print(n,"stood at",np.round(w.player.pos,2),"room",w.player.room_id)
    if use: print(n,"used door at",np.round(w.player.pos,2),dict(w.state))
    if w.player.room_id!=last: last=w.player.room_id; print(n,"now in",last,np.round(w.player.pos,2))
print(n,"chunks, missed",s.missed,"end",np.round(w.player.pos,2),dict(w.state))
p=np.array(path)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,2,figsize=(22,12),width_ratios=(3,1))
for a,(zone,fld) in zip(ax,((None,w.field()),(5,w.field(5)))):
    v=np.array([k for k,x in fld._voxels.items()]); s_=fld.voxel_size
    v=v*s_ ; hi=(v[:,2]>.4)&(v[:,2]<1.8); lo=(v[:,2]<.25)
    a.scatter(v[lo,0],v[lo,1],s=1,c="#cce5cc"); a.scatter(v[hi,0],v[hi,1],s=1,c="k"); a.plot(p[:,0],p[:,1],"r-",lw=1)
    for q in places: a.plot(q[0],q[1],"bo")
    for r in held.values() if zone else ():
        x,y=np.meshgrid(np.arange(-40,40,.1),np.arange(-40,40,.1)); a.contour(x,y,r.off(np.stack([x,y],-1))[0].reshape(x.shape),[0],colors="orange")
    for d in w.affordances.items.values(): l=np.array(d.leaf); a.plot(l[:2,0],l[:2,1],"m-",lw=3)
    a.set_aspect("equal"); a.set_title(str(zone))
q=np.array([v[:2] for v in places]); lo,hi_=q.min(0)-14,q.max(0)+14; ax[0].set_xlim(lo[0],hi_[0]); ax[0].set_ylim(lo[1],hi_[1])
r=np.array([v[:2] for v in places if v[2]==5] or [(0,0)]).mean(0); ax[1].set_xlim(r[0]-7,r[0]+7); ax[1].set_ylim(r[1]-7,r[1]+7)
from scipy.ndimage import label; from live.ground import Ground
g=Ground(w.field(None)); parts,n_=label(g.free); at=[parts[c] if (c:=g.snap(v)) else 0 for v in places if v[2] not in held]; print("places in one piece of ground:", all(v==at[0] for v in at), at)
x,y=np.argwhere(g.free & (parts!=at[0])).T; ax[0].scatter((x+g.lo[0]+.5)*.25,(y+g.lo[1]+.5)*.25,s=2,c="red")
plt.savefig(src+"/plan.jpg",dpi=70,bbox_inches="tight")
