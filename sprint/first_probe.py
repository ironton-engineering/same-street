"""First GPU job of the sprint: can the spot painter make a room, and the second district, as well as it makes the street?
neural/.venv/bin/python sprint/first_probe.py -> pictures in bench/out/sprint_probe/. About 5 minutes. Written December 22 but not run: the card was busy."""
import sys, time
R='/home/ironton/coding/same-street'; sys.path[:0]=[R]
from pathlib import Path
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from live.plan360 import PLAIN, paint_round, seen_from
from neural.imagine import Imaginer, Painter, _erode
from neural.lift import Lifter
from neural.memory import Memory, look_pose
from neural.pano import ENLARGE, TIDY, enlarge, redraw
from neural.spot import Spots, PH, PW, TALL
from world.context_router import ContextRouter
out=Path(R)/'bench/out/sprint_probe'; out.mkdir(exist_ok=True); H,W=704,1280
save=lambda x,n: Image.fromarray((x*255+.5).clamp(0,255).byte().cpu().numpy()).save(out/n,quality=90)
load=lambda p: torch.from_numpy(np.asarray(Image.open(p).convert('RGB').resize((W,H),Image.LANCZOS)).copy()).cuda()
ROOM="The spot is in the middle of one small closed room with walls, floor and ceiling all round and one doorway. "
txt=lambda d,z: next(a.prompt for a in ContextRouter.from_spec(f'{R}/specs/{d}').anchors if a.zone_id==z)
T={}
def tick(k,t): T[k]=round(time.time()-t,1); print(k,T[k],'s peak',round(torch.cuda.max_memory_allocated()/2**30,1),'GiB',flush=True)
with torch.no_grad(), gpu_lock():
    t=time.time(); L=Lifter(); P=Painter(fast=True); tick('load',t)
    shop,rest=txt('coral_mile',5),txt('coral_mile',6); PL=PLAIN.replace('street view','indoor'); TD=TIDY.replace('street view','indoor').replace(', with one even sky','')
    P.encode([PL+ROOM+shop,PL+ROOM+rest,TD+shop,TD+rest,ENLARGE])
    photo=load(f'{R}/specs/coral_mile/references/02_solano_interior_restroom.png'); q=L(photo); K=q['K'].cpu().numpy(); fov=q.get('fov_x')
    pos=(0.,-11.,1.55)
    for name,pr,pic in (('shop',shop,photo),('restroom',rest,None)):
        for s in (0,1):
            t=time.time(); lend=Memory(); known=torch.zeros(PH,PW,dtype=torch.bool,device='cuda'); img=torch.full((PH,PW,3),.5,device='cuda')
            if pic is not None:
                lend.add(pic,torch.full((H,W),10.,device='cuda'),look_pose(pos,90.,0.),K,sky=False); img,known,_=seen_from(lend,pos,90.,PH,PW,TALL)
            b=paint_round(P,torch.where(known[...,None],img,.5),_erode(known,2),PL+ROOM+pr,s)
            b=redraw(P,b,TD+pr,start=1.0,seed=s,win=(60,180)); save(b,f'{name}_{s}.jpg'); tick(f'{name}_{s} plan',t)
    # store the shop as one spot, then look from 2 m away in two directions: does the room hold together?
    t=time.time(); mem=Memory(); S=Spots(Imaginer(mem,K,H,W,painter=P,lifter=L),print); b=torch.from_numpy(np.asarray(Image.open(out/'shop_0.jpg'))/255.).float().cuda()
    print(S.put(b,pos,90.,shop,zone=5,sky=False)); tick('shop stored',t)
    rows=[]
    for step in (0,1,2):
        row=[]
        for yaw in (90,180,270,0):
            p=look_pose((pos[0]+step*.6,pos[1]+step*.8,pos[2]),yaw); r=mem.render(p,K,H,W,None,allow_sky=False); row.append((r['rgb']*r['known'][...,None])[::2,::2])
        rows.append(torch.cat(row,1))
    save(torch.cat(rows,0).float(),'shop_move.jpg')
    # the second district, no code change
    t=time.time(); photo=load(f'{R}/specs/calder_bend/references/01_tram_street_hardware.png'); K=L(photo)['K'].cpu().numpy(); mem=Memory(); S=Spots(Imaginer(mem,K,H,W,painter=P,lifter=L),print)
    r=ContextRouter.from_spec(f'{R}/specs/calder_bend'); SC=r.anchors[0].prompt+' '+r.anchors[0].visual_meta['opposing_terrace']+'. '+r.anchors[0].visual_meta['overhead']
    o=S.first(photo,(0.,-20.,1.65),90.,SC,seeds=range(4)); save(o['pano'],'calder.jpg'); print({k:v for k,v in o.items() if k not in('pano','plan')}); tick('calder',t)
    # renderer and painter in one process: how much is left?
    print('allocated with painter + depth loaded',round(torch.cuda.memory_allocated()/2**30,1),'GiB')
print(T)
