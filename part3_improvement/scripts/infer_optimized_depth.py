"""Reusable RGB-only inference with frozen Small weights and three deployment presets."""
from pathlib import Path
import argparse,os,sys,json,time,hashlib
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('WANDB_MODE','disabled')
import numpy as np,cv2,torch
from train_residual_refiner import make_model
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class OptimizedDepth:
 def __init__(self,preset='ensemble'):
  assert preset in ['scalar','refiner','ensemble'];self.preset=preset
  sys.path.insert(0,str(ROOT/'third_party/UniDepth'));from unidepth.models import UniDepthV2
  self.base=UniDepthV2.from_pretrained('/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14',local_files_only=True).cuda().eval()
  final=ROOT/'part3_improvement/results/scene_cv_5fold/fused_refiner_v2/final_model';self.frozen=json.loads((final/'frozen.json').read_text());self.scale=self.frozen['initial_scalar'];self.models=[]
  if preset!='scalar':
   for rec in self.frozen['models']:
    if preset=='refiner' and rec['total_epochs']!=12:continue
    assert sha(final/rec['file'])==rec['sha256'];m=make_model(self.scale).cuda().eval();m.load_state_dict(torch.load(final/rec['file'],map_location='cpu',weights_only=False)['state_dict']);self.models.append(m)
 @torch.inference_mode()
 def __call__(self,rgb):
  assert rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8
  x=torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).cuda()
  if self.preset=='ensemble':
   d=self.base.infer(torch.stack([x,x.flip(-1)]))['depth'].float();raw=torch.exp(.5*(d[0:1].log()+d[1:2].flip(-1).log()))
  else:raw=self.base.infer(x)['depth'].float()
  if self.preset=='scalar':result=raw*self.scale
  else:
   r=x[None].float()/255;rr=torch.cat([r,r.flip(-1)]);dd=torch.cat([raw,raw.flip(-1)]);deltas=[]
   with torch.autocast('cuda',dtype=torch.float16):
    for net in self.models:
     _,z=net(rr,dd);deltas.append(.5*(z[0:1]+z[1:2].flip(-1)))
   result=raw*self.scale*torch.exp(torch.stack(deltas).float().mean(0))
  output=result.squeeze().float().cpu().numpy();assert output.shape==rgb.shape[:2] and np.isfinite(output).all() and (output>0).all()
  return output

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--preset',choices=['scalar','refiner','ensemble'],default='ensemble');args=p.parse_args()
 if args.out.exists():raise FileExistsError('Choose a new output directory; existing data are preserved')
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 bgr=cv2.imread(str(args.image));assert bgr is not None;rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);model=OptimizedDepth(args.preset)
 for _ in range(3):warm=model(rgb)
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter();depth=model(rgb);torch.cuda.synchronize();elapsed=time.perf_counter()-t
 args.out.mkdir(parents=True,exist_ok=False);np.save(args.out/'depth_m.npy',depth)
 cv2.imwrite(str(args.out/'rgb.png'),bgr);color=cv2.applyColorMap(np.uint8(np.clip(depth/10,0,1)*255),cv2.COLORMAP_TURBO);cv2.imwrite(str(args.out/'depth_0_to_10m.png'),color)
 a=np.clip((depth-2.)/1.,0,1);den=cv2.GaussianBlur(a,(0,0),12);bg=cv2.GaussianBlur(rgb.astype(np.float32)*a[...,None],(0,0),12)/np.maximum(den[...,None],1e-5);app=np.rint(np.clip((1-a[...,None])*rgb+a[...,None]*bg,0,255)).astype(np.uint8)
 cv2.imwrite(str(args.out/'background_blur.png'),cv2.cvtColor(app,cv2.COLOR_RGB2BGR))
 record={'preset':args.preset,'input':str(args.image),'input_sha256':sha(args.image),'shape':list(depth.shape),'depth_units':'meters, raw floating point; no test-scale fitting or per-image normalization','visualization_range_m':[0,10],
 'warmups':3,'inference_seconds_with_host_transfers_and_numpy_output':elapsed,'peak_gpu_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'fp16':True,'frozen':model.frozen,
 'application':{'focus_m':2,'transition_m':1,'sigma_px':12,'renderer':'background-only normalized convolution'}}
 (args.out/'metadata.json').write_text(json.dumps(record,indent=2));print('INFERENCE_COMPLETE',args.out,flush=True)
if __name__=='__main__':main()
