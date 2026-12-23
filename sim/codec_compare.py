import numpy as np,cv2
S='sim/out/detail/'
L=lambda n:np.load(S+n+'.npy')[...,::-1].copy(); P0=L('paint0')[160:480,360:1000]; g=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype(np.float32); B=lambda x,s:x if s==0 else cv2.GaussianBlur(x,(0,0),s)
x=cv2.imread(S+'x.png')[160:480,360:1000]
ims={'small codec':L('tae')[160:480,360:1000],'full codec':L('full5'),'full encoder, small decoder':L('taedec'),'small encoder, full decoder':L('taeenc'),'shown by the game':x}
P=g(P0); rows=[P0]
for n,q in ims.items():
    f=cv2.calcOpticalFlowFarneback(P.astype(np.uint8),g(q).astype(np.uint8),None,.5,4,21,4,7,1.5,0); h,w=P.shape; m=np.stack(np.meshgrid(np.arange(w),np.arange(h)),-1).astype(np.float32)+f; k=g(cv2.remap(q,m[...,0],m[...,1],cv2.INTER_CUBIC))
    print(n,[round(float(np.corrcoef((B(P,a)-B(P,b)).ravel(),(B(k,a)-B(k,b)).ravel())[0,1])*100) for a,b in((0,1),(1,2),(2,4),(4,8))]); rows.append(q)
c=lambda i,t:cv2.putText(cv2.resize(i[80:240,160:480],(640,320),interpolation=cv2.INTER_CUBIC),t,(8,312),0,.7,(0,255,255),2)
T=['painting']+list(ims); r=[c(i,t) for i,t in zip(rows,T)]
cv2.imwrite('sim/out/detail/codecs.png',np.vstack([np.hstack(r[:3]),np.hstack(r[3:])]))
