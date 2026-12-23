import sys; from pathlib import Path
ROOT=Path("/home/ironton/coding/same-street"); sys.path[:0]=[str(ROOT),str(ROOT/"neural/third_party/EdenLive")]
import imageio.v2 as imageio,numpy as np,torch,torch.nn.functional as F
from live.gpu import gpu_lock
from live.tae import TAE,WEIGHTS,_run
from diffusers import AutoencoderKLWan
from edenlive.models.adapters.wan22_diffusers.adapter import Wan22DiffusersAdapter as A
fr=np.stack([f for f in imageio.get_reader(ROOT/"bench/out/exp05/case/recording.mp4")][:33])
vae=A._load_vae_from_original(AutoencoderKLWan,str(WEIGHTS/"vae-5b/Wan2.2_VAE.pth"),str(WEIGHTS/"vae-5b"),torch.bfloat16)
psnr=lambda a,b: round(float(-10*torch.log10(((a.float()-b.float())/255).pow(2).mean())),2)
corr=lambda a,b: round(float(torch.corrcoef(torch.stack([a.flatten(),b.flatten()]))[0,1]),4)
with gpu_lock(),torch.no_grad():
    x=torch.from_numpy(fr).cuda(); vae.cuda(); tae=TAE(dtype=torch.float32)
    raw=vae.encode((x.permute(3,0,1,2)[None].float()/127.5-1).bfloat16()).latent_dist.mode().float()
    m,s=tae.mean.view(1,48,1,1,1),tae.std.view(1,48,1,1,1); nz=(raw-m)/s
    px=x.permute(0,3,1,2).float()/255
    for lead in range(4):
        y=torch.cat([px[:1].expand(lead,-1,-1,-1),px]); y=torch.cat([y,y[-1:].expand((-len(y))%4,-1,-1,-1)])
        for scale in (1,):
            z=_run(tae.encoder,F.pixel_unshuffle(y,2),{}).transpose(0,1)[None]; n=min(z.shape[2],raw.shape[2])
            print("lead",lead,"vs raw",corr(z[:,:,1:n],raw[:,:,1:n]),"vs normalised",corr(z[:,:,1:n],nz[:,:,1:n]),"abs err raw",round(float((z[:,:,1:n]-raw[:,:,1:n]).abs().mean()),3),"norm",round(float((z[:,:,1:n]-nz[:,:,1:n]).abs().mean()),3))
    for name,z in (("raw",raw),("normalised",nz)):
        d=F.pixel_shuffle(_run(tae.decoder,z[0].transpose(0,1),{}),2).clamp(0,1).permute(0,2,3,1)*255
        print("decode",name,[(k,psnr(d[k:k+33],x[:len(d[k:k+33])])) for k in range(0,4)])
    o=((vae.decode(raw.bfloat16()).sample[0].permute(1,2,3,0).float()+1)*127.5).clamp(0,255); print("wan",psnr(o,x),"first frame",psnr(o[0],x[0]),"later",psnr(o[8:],x[8:]))
    d=F.pixel_shuffle(_run(tae.decoder,raw[0].transpose(0,1),{}),2).clamp(0,1).permute(0,2,3,1)*255; d=d[3:]
    print("small first",psnr(d[0],x[0]),"later",psnr(d[8:],x[8:]),"mean colour shift",[(round(float(v),2)) for v in (d-x).mean((0,1,2))])
    from PIL import Image
    c=lambda t: t[24,200:500,500:1000].clamp(0,255).byte().cpu().numpy()
    Image.fromarray(np.vstack([c(x.float()),c(o),c(d)])).save("/tmp/claude-1000/-home-ironton-coding-same-street/b392061d-e42f-4bb0-88bf-3f491381ff9b/scratchpad/tae.png")
