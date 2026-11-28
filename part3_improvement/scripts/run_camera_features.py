"""Independent development-only camera/feature calibration. No test data read."""
import os
os.environ.setdefault('WANDB_MODE','disabled'); os.environ.setdefault('HF_HUB_OFFLINE','1')
from pathlib import Path
import json, sys, time, hashlib
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.optimize import minimize
from scene_cv_absrel_scale import load_folds, vectors, metrics, digest
ROOT=Path.cwd(); OUT=ROOT/'part3_improvement/results/camera_feature_refiner_v1'
DATA=Path('/data/disk1/shared/aiaa3201/project3_depth')
WEIGHTS=Path('/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14')
SPEC={'epochs':20,'batch':16,'lr':.001,'lr_min':.00005,'weight_decay':.01,'penalty':.15,'alpha':[.5,1.], 'features':'256 decoder + 64 pooled last depth_mlp + logdepth + logconfidence', 'fit_pixels':4096,'head_pixels':2048,'folds':'reuse scene_cv_5fold/folds.json', 'selection':'AbsRel primary; require RMSE and delta1 improve vs scalar and AbsRel improve vs camera; ties <=1e-6 prefer fewer parameters then lower alpha', 'test_access':False,'history':'Previous experiment test results and external handoff test scores already inspected; selection here uses development only.'}
def write(p,obj):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)); tmp.replace(p)
def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'protocol.json'
    if p.exists(): assert json.loads(p.read_text())==SPEC
    else: write(p,SPEC)
    return loadmat(DATA/'splits.mat')['trainNdxs'].reshape(-1).astype(int)-1

def model():
    sys.path.insert(0,str(ROOT/'third_party/UniDepth'))
    from unidepth.models import UniDepthV2
    return UniDepthV2.from_pretrained(str(WEIGHTS),local_files_only=True).cuda().eval()

def extract():
    ids=setup(); path=OUT/'development.h5'; net=model(); captured={}
    handle=net.pixel_decoder.depth_layer.depth_mlp[-1].register_forward_hook(lambda m,i,o:captured.update(last=o.detach()))
    with h5py.File(path,'a') as f,h5py.File(DATA/'nyu_depth_v2_labeled.mat','r') as src:
        if 'done' not in f:
            f.create_dataset('index',data=ids); f.create_dataset('done',(795,),dtype='bool')
        assert np.array_equal(f['index'][:],ids)
        for pos,index in enumerate(ids):
            if f['done'][pos]:continue
            x=torch.from_numpy(src['images'][int(index)].transpose(2,1,0).copy()).permute(2,0,1).cuda()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                result=net.infer(x)
            depth=result['depth'].float(); base=result['depth_features'].float()
            assert base.ndim==4 and base.shape[1]==256,base.shape
            last=captured['last']; assert last.ndim==4 and last.shape[-1]==64,last.shape
            local=F.avg_pool2d(last.float().permute(0,3,1,2),8)
            assert local.shape[-2:]==base.shape[-2:],(local.shape,base.shape)
            grid=torch.cat([base,local,F.adaptive_avg_pool2d(depth.clamp_min(1e-6).log(),base.shape[-2:]),F.adaptive_avg_pool2d(result['confidence'].float().clamp_min(1e-6).log(),base.shape[-2:])],1).half().cpu().numpy()[0]
            pred=depth.squeeze().cpu().numpy(); K=result['intrinsics'].float().squeeze().cpu().numpy()
            assert pred.shape==(480,640) and grid.shape[0]==322 and K.shape==(3,3)
            assert np.isfinite(grid).all() and np.isfinite(pred).all() and (pred>0).all() and K[0,0]>0 and K[1,1]>0
            if 'depth' not in f:
                f.create_dataset('depth',(795,480,640),dtype='f4',chunks=(1,480,640),compression='lzf')
                f.create_dataset('features',(795,*grid.shape),dtype='f2',chunks=(1,*grid.shape),compression='lzf')
                f.create_dataset('K',(795,3,3),dtype='f4')
            if pos==0:
                handle.remove()
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16): plain=net.infer(x)['depth'].float().squeeze().cpu().numpy()
                diff=float(np.max(np.abs(plain-pred))); assert np.allclose(plain,pred,atol=.001,rtol=.001),diff
                handle=net.pixel_decoder.depth_layer.depth_mlp[-1].register_forward_hook(lambda m,i,o:captured.update(last=o.detach()))
                write(OUT/'extraction_smoke.json',{'features_shape':list(grid.shape),'hook_depth_max_difference_m':diff,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)})
                print('FEATURE SMOKE PASS',grid.shape,'hook max difference',diff,flush=True)
            f['depth'][pos]=pred;f['features'][pos]=grid;f['K'][pos]=K;f.flush();f['done'][pos]=True;f.flush()
            if (pos+1)%50==0:print('EXTRACTED',pos+1,'/795',flush=True)
    print('DEVELOPMENT EXTRACTION COMPLETE',flush=True)

class Head(torch.nn.Module):
    def __init__(self,stats,nonlinear):
        super().__init__()
        for name,value in zip(['mu','std','localstd'],stats): self.register_buffer(name,torch.as_tensor(value,dtype=torch.float32)[None,:,None,None])
        self.global_head=torch.nn.Conv2d(322,1,1)
        self.local_head=torch.nn.Sequential(torch.nn.Conv2d(322,16,1),torch.nn.SiLU(),torch.nn.Conv2d(16,1,1,bias=False)) if nonlinear else torch.nn.Conv2d(322,1,1,bias=False)
        torch.nn.init.zeros_(self.global_head.weight);torch.nn.init.zeros_(self.global_head.bias)
        final=self.local_head[-1] if nonlinear else self.local_head;torch.nn.init.zeros_(final.weight)
    def forward(self,t):
        p=t.mean((2,3),keepdim=True)
        g=self.global_head(((p-self.mu)/self.std).clamp(-6,6))
        local=self.local_head(((t-p)/self.localstd).clamp(-6,6))
        return .25*torch.tanh((g+local-local.mean((2,3),keepdim=True))/.25)

def camera(p,g,z,fit):
    zm=float(z[fit].mean()); zz=z[fit]-zm; pp=p[fit];gg=g[fit]
    def objective(v):
        raw=pp*np.exp(v[0]+v[1]*zz[:,None]); clipped=raw.clip(.001,10)
        loss=np.abs(clipped-gg)/gg; grad=np.sign(clipped-gg)/gg*raw*((raw>.001)&(raw<10))
        return loss.mean(),np.array([grad.mean(),(grad*zz[:,None]).mean()])
    candidates=[]
    for a in [-1.,0.,1.]:
        res=minimize(objective,[np.log(.943568),a],jac=True,method='L-BFGS-B',bounds=[(np.log(.5),np.log(1.5)),(-2,2)],options={'maxiter':150,'maxls':40,'ftol':1e-12,'gtol':1e-8})
        if res.success and np.isfinite(res.fun):candidates.append(res)
    if not candidates:
        res=minimize(lambda v:objective(v)[0],[np.log(.943568),0],method='Powell',bounds=[(np.log(.5),np.log(1.5)),(-2,2)])
        assert res.success;candidates=[res]
    best=min(candidates,key=lambda r:r.fun)
    return {'b':float(best.x[0]),'a':float(best.x[1]),'zmean':zm,'fit_sample_absrel':float(best.fun)}
def scales(cam,z): return np.exp(cam['b']+cam['a']*(z-cam['zmean']))
def stats_for(t,fit):
    means=t[fit].mean((2,3)); return [means.mean(0).cpu().numpy(),means.std(0,unbiased=False).clamp_min(.001).cpu().numpy(),t[fit].var((2,3),unbiased=False).mean(0).sqrt().clamp_min(.001).cpu().numpy()]
def train(t,p,g,coords,fit,cam,z,nonlinear,seed):
    torch.manual_seed(seed); net=Head(stats_for(t,fit),nonlinear).cuda(); optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,20,eta_min=.00005)
    pp=torch.tensor(p[:,:2048],device='cuda',dtype=torch.float32);gg=torch.tensor(g[:,:2048],device='cuda',dtype=torch.float32)
    scale=torch.tensor(scales(cam,z),device='cuda',dtype=torch.float32)
    rng=np.random.default_rng(seed)
    for epoch in range(20):
        losses=[]
        for batch in np.array_split(rng.permutation(fit),int(np.ceil(len(fit)/16))):
            r=net(t[batch]); sample=F.grid_sample(r,coords[batch],align_corners=False,padding_mode='border').reshape(len(batch),-1)
            pred=pp[batch]*scale[batch,None]*sample.exp()
            loss=((pred.clamp(.001,10)-gg[batch]).abs()/gg[batch]).mean()+.15*sample.square().mean()
            assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        schedule.step(); print('HEAD',int(nonlinear),'epoch',epoch+1,'loss',np.mean(losses),flush=True)
    return net.eval()
def evaluate(f,src,ids,positions,cam,z,net=None,alpha=1.):
    rows=[]
    with torch.inference_mode():
        for pos in positions:
            pred=f['depth'][pos].astype('float64')*float(scales(cam,z[pos]))
            if net is not None:
                t=torch.tensor(f['features'][pos][None].astype('float32'),device='cuda'); r=F.interpolate(net(t),size=(480,640),mode='bilinear',align_corners=False).squeeze().cpu().numpy()
                pred*=np.exp(alpha*r.astype('float64'))
            p,g=vectors(pred,src['depths'][int(ids[pos])].T);rows.append({'position':int(pos),'index':int(ids[pos]),**metrics(p,g,1.)})
    return rows
def avg(rows):return {key:float(np.mean([r[key] for r in rows])) for key in ['absrel','rmse_m','delta1']}
def run_cv():
    ids=setup(); foldpath=ROOT/'part3_improvement/results/scene_cv_5fold/folds.json'; fold=load_folds(json.loads(foldpath.read_text()),ids)
    with h5py.File(OUT/'development.h5','r') as f,h5py.File(DATA/'nyu_depth_v2_labeled.mat','r') as src:
        assert f['done'][:].all(); K=f['K'][:];z=.5*(np.log(K[:,0,0]/640)+np.log(K[:,1,1]/480))
        t=torch.tensor(f['features'][:].astype('float32'),device='cuda')
        p=[];g=[];xy=[]
        for pos,index in enumerate(ids):
            gt=src['depths'][int(index)].T; mask=np.zeros((480,640),bool);mask[45:471,41:601]=True;mask &= np.isfinite(gt)&(gt>.001)&(gt<10)
            chosen=np.random.default_rng(20261115+int(index)).choice(np.flatnonzero(mask),4096,replace=False)
            p.append(f['depth'][pos].ravel()[chosen]);g.append(gt.ravel()[chosen]);y,x=np.unravel_index(chosen[:2048],(480,640));xy.append(np.stack([2*(x+.5)/640-1,2*(y+.5)/480-1],-1))
        p=np.asarray(p,dtype='float64');g=np.asarray(g,dtype='float64');coords=torch.tensor(np.asarray(xy)[:,None],device='cuda',dtype=torch.float32)
        rows={}; params=[]
        for k in range(5):
            fit=np.flatnonzero(fold!=k);held=np.flatnonzero(fold==k); print('FOLD',k,'fit',len(fit),'held',len(held),flush=True)
            cam=camera(p,g,z,fit);params.append(cam);write(OUT/f'camera_fold{k}.json',cam)
            cr=evaluate(f,src,ids,held,cam,z);rows.setdefault('camera',[]).extend(cr);print('CAMERA',avg(cr),flush=True)
            for nonlinear in [False,True]:
                kind='nonlinear' if nonlinear else 'linear'; path=OUT/f'{kind}_fold{k}.pt'
                if path.exists():
                    net=Head(stats_for(t,fit),nonlinear).cuda(); net.load_state_dict(torch.load(path,weights_only=True))
                else:
                    net=train(t,p,g,coords,fit,cam,z,nonlinear,20261115+100*k+23);torch.save(net.state_dict(),path)
                for alpha in [.5,1.]:
                    key=f'{kind}_{alpha}'; result=evaluate(f,src,ids,held,cam,z,net,alpha);rows.setdefault(key,[]).extend(result);print(key,avg(result),flush=True)
            write(OUT/'progress.json',{'completed_fold':k,'metrics':{key:avg(rr) for key,rr in rows.items()}})
        summary={key:avg(rr) for key,rr in rows.items()}; scalar={'absrel':.10413203709756363,'rmse_m':.41767728906139984,'delta1':.898152083359697}
        eligible=[key for key,v in summary.items() if key!='camera' and v['absrel']<summary['camera']['absrel']-1e-6 and v['absrel']<scalar['absrel']-1e-6 and v['rmse_m']<scalar['rmse_m']-1e-6 and v['delta1']>scalar['delta1']+1e-6]
        best=None
        if eligible:
            lowest=min(summary[key]['absrel'] for key in eligible); tied=[key for key in eligible if summary[key]['absrel']<=lowest+1e-6];best=min(tied,key=lambda key:(key.startswith('nonlinear'),float(key.split('_')[1])))
        write(OUT/'oof_per_image.json',rows);write(OUT/'cv_summary.json',{'metrics':summary,'selected':best,'folds_sha256':digest(foldpath),'development_sha256':digest(OUT/'development.h5'),'test_access':False})
        print('FINAL DEVELOPMENT OOF',json.dumps(summary,indent=2),'SELECTED',best,flush=True)
        if best:
            nonlinear=best.startswith('nonlinear');cam=camera(p,g,z,np.arange(795));net=train(t,p,g,coords,np.arange(795),cam,z,nonlinear,20262115)
            torch.save(net.state_dict(),OUT/'final_model.pt');write(OUT/'frozen.json',{'camera':cam,'kind':best.split('_')[0],'alpha':float(best.split('_')[1]),'model_sha256':digest(OUT/'final_model.pt'),'protocol_sha256':digest(OUT/'protocol.json'),'fit_images':795,'test_evaluation':False})
            print('FINAL MODEL FROZEN; NO TEST EVALUATION',flush=True)
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    if mode in ['extract','all']:extract()
    if mode in ['cv','all']:run_cv()
