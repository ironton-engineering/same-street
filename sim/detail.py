"""How much of the painting's fine detail the live picture loses, and what it looks like with that detail put back (processor only; start view of test run 2)."""
import json,glob,math,subprocess,numpy as np,cv2
import tempfile; S=tempfile.mkdtemp()+'/'; R='sprint/out/run2/walk/play/'
cv2.setNumThreads(6)
def frame(v,s):
    subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{s:.4f}','-i',v,'-frames:v','1',S+'x.png']); return cv2.imread(S+'x.png')
def bands(im):          # strength of detail by size: 1-2 px, 2-4 px, 4-8 px, relative to the picture's contrast
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32); b=[g]+[cv2.GaussianBlur(g,(0,0),s) for s in (1,2,4)]
    return [round(float((b[i]-b[i+1]).std()/g.std()*100),1) for i in range(3)]
ev=[json.loads(l) for l in open(R+'events.jsonl')]; K=np.array(json.load(open(R+'K.json')))
v=[e for e in ev if e['what']=='view' and e['place']=='start'][0]; f=v['last']; shown=frame(R+'video.mp4',f/24)
best=min((abs((math.degrees(math.atan2(d['c2w'][1,2],d['c2w'][0,2]))-v['yaw']+180)%360-180)+100*(abs(d['c2w'][2,2])>.2),p) for p in glob.glob('live/out/streets/block6_live/mem/kf_*.npz') for d in [np.load(p)] if json.loads(str(d['meta'])).get('spot')==0)
d=np.load(best[1]); paint=cv2.cvtColor(d['rgb'],cv2.COLOR_RGB2BGR); print('painting off by',best[0],'K shown',K[0,0],K[0,2],'K painting',d['K'][0,0],d['K'][0,2])
P=np.fromfile(R+'frames.f64').reshape(-1,18)[f,:16].reshape(4,4); H=K@P[:3,:3].T@d['c2w'][:3,:3]@np.linalg.inv(d['K']); paint=cv2.warpPerspective(paint,H,(1280,704),borderMode=cv2.BORDER_REFLECT)
# align what is left
a,b=[cv2.GaussianBlur(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(0,0),2) for x in (shown,paint)]
fl=cv2.calcOpticalFlowFarneback(a,b,None,.5,4,31,4,7,1.5,0); print('painting against shown, shift in px: median',np.round(np.median(np.hypot(fl[...,0],fl[...,1])),2),'p90',np.round(np.percentile(np.hypot(fl[...,0],fl[...,1]),90),2))
lo=lambda x,s=3:cv2.GaussianBlur(x.astype(np.float32),(0,0),s)
same=np.abs(lo(shown,4)-lo(paint,4)*(lo(shown,40)/(lo(paint,40)+1))).mean(-1); w=cv2.GaussianBlur(np.clip((40-same)/20,0,1).astype(np.float32),(0,0),4)[...,None]
gain=np.clip(lo(shown,12).std()/lo(paint,12).std(),.8,1.3); mix=np.clip(lo(shown)*w+shown*(1-w)+(paint-lo(paint))*gain*w,0,255).astype(np.uint8)
print('share of the picture that takes its detail from the painting',round(float(w.mean())*100))
real=[bands(frame(p,5)) for p in sorted(glob.glob('eval/reference/vote/*.mp4'))[::2]]
print('detail 1-2, 2-4, 4-8 px: real',np.median(real,0),' painting',bands(paint),' shown',bands(shown),' shown with the painting\'s detail',bands(mix)); print('run 1',bands(frame('sprint/out/run1/walk/play/video.mp4',28/24)))
c=lambda x,y=250,q=430: x[y:y+300,q:q+560]
row=lambda y,q: np.hstack([c(paint,y,q),c(shown,y,q),c(mix,y,q)])
cv2.imwrite('sim/out/detail/start.png',np.vstack([row(180,430),row(180,40)]))
