import os; os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,time,glob,json,math,numpy as np,torch,cv2; sys.path[:0]=['.','live/vendor']; torch.set_num_threads(12); cv2.setNumThreads(4)
from live.tae import TAE,WEIGHTS
S='sim/out/detail/'
print(sorted(p.name for p in WEIGHTS.iterdir()),[p.name for p in (WEIGHTS/'vae-5b').iterdir()])
import numpy as np
paint=None
for p in glob.glob('live/out/streets/block6_live/mem/kf_*.npz'):
    d=np.load(p)
    if json.loads(str(d['meta'])).get('spot')==0 and abs(d['c2w'][2,2])<.2 and abs((math.degrees(math.atan2(d['c2w'][1,2],d['c2w'][0,2]))-40+180)%360-180)<2: paint=d['rgb']
x=torch.from_numpy(paint.copy()).float()/255; t=time.time()
with torch.no_grad():
    v=TAE(device='cpu',dtype=torch.float32); z=v.encode(x[None].expand(9,-1,-1,-1)); y=v.decode(z)
print('small codec',tuple(z.shape),tuple(y.shape),y.dtype,round(time.time()-t),'s')
y=y[-1]; y=y.numpy() if y.dtype==torch.uint8 else (y.clamp(0,1).numpy()*255).astype(np.uint8); y=y if y.shape[-1]==3 else y.transpose(1,2,0)
np.save(S+'tae.npy',y); np.save(S+'paint0.npy',paint)
f=[q for q in (WEIGHTS/'vae-5b').iterdir() if q.suffix in('.safetensors','.pth')]
if f:
    from diffusers import AutoencoderKLWan
    t=time.time(); a=AutoencoderKLWan.from_pretrained(WEIGHTS/'vae-5b',torch_dtype=torch.float32).eval()
    with torch.no_grad(): m=a.encode((x.permute(2,0,1)[None,:,None]*2-1)).latent_dist.mode(); w=a.decode(m).sample[0,:,0]
    np.save(S+'vae.npy',((w.clamp(-1,1)+1)*127.5).permute(1,2,0).numpy().astype(np.uint8)); print('full codec',tuple(m.shape),round(time.time()-t),'s')
