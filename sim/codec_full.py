import os; os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,time,numpy as np,torch; sys.path[:0]=['.','neural/third_party/EdenLive']; torch.set_num_threads(12)
from live.tae import TAE,WEIGHTS
from diffusers import AutoencoderKLWan
from edenlive.models.adapters.wan22_diffusers.adapter import Wan22DiffusersAdapter as A
S='sim/out/detail/'
vae=A._load_vae_from_original(AutoencoderKLWan,str(WEIGHTS/'vae-5b/Wan2.2_VAE.pth'),str(WEIGHTS/'vae-5b'),torch.float32).eval()
x=torch.from_numpy(np.load(S+'paint0.npy').copy()).float()[160:480,360:1000]/127.5-1; t=time.time()
with torch.no_grad():
    v=x.permute(2,0,1)[None,:,None]; m=vae.encode(v).latent_dist.mode(); w=vae.decode(m).sample
    print('full, one picture',tuple(m.shape),tuple(w.shape),round(time.time()-t),'s'); np.save(S+'full1.npy',((w[0,:,0].clamp(-1,1)+1)*127.5).permute(1,2,0).numpy().astype(np.uint8))
    t=time.time(); m=vae.encode(v.expand(-1,-1,5,-1,-1)).latent_dist.mode(); w=vae.decode(m).sample; print('full, five pictures',tuple(m.shape),round(time.time()-t),'s'); np.save(S+'full5.npy',((w[0,:,-1].clamp(-1,1)+1)*127.5).permute(1,2,0).numpy().astype(np.uint8))
    tae=TAE(device='cpu',dtype=torch.float32); mean,std=tae.mean.view(1,48,1,1,1),tae.std.view(1,48,1,1,1); y=tae.decode((m-mean)/std)[-1]; np.save(S+'taedec.npy',y.numpy() if y.dtype==torch.uint8 else (y.clamp(0,1)*255).byte().numpy())
    tae.reset(); z=tae.encode(((v+1)/2)[0].permute(1,2,3,0).expand(5,-1,-1,-1)); w=vae.decode(z*std+mean).sample; np.save(S+'taeenc.npy',((w[0,:,-1].clamp(-1,1)+1)*127.5).permute(1,2,0).numpy().astype(np.uint8))
