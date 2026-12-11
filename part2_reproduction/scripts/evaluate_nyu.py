"""Course NYU protocol; RGB-only raw metric inference, no scale alignment."""
from pathlib import Path
import os,sys,json,time,csv,platform,subprocess
import numpy as np,cv2,h5py,torch
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[2];PART=ROOT/'part2_reproduction';OUT=PART/'results/nyu';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'third_party/UniDepth'))
from unidepth.models import UniDepthV2
DATA=Path(os.environ.get('PROJECT3_DATA_DIR','/data/disk1/shared/aiaa3201/project3_depth'));WEIGHTS=Path(os.environ.get('PROJECT3_WEIGHTS_DIR','/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14'))
indices=loadmat(DATA/'splits.mat')['testNdxs'].reshape(-1).astype(int)-1
train=loadmat(DATA/'splits.mat')['trainNdxs'].reshape(-1).astype(int)-1
assert len(indices)==654 and len(train)==795 and not set(indices)&set(train)
model=UniDepthV2.from_pretrained(str(WEIGHTS)).cuda().eval()
rows=[];shapes=set();hook=model.pixel_encoder.register_forward_pre_hook(lambda m,a:shapes.add(tuple(a[0].shape)))
def metrics(pred,gt):
 mask=np.zeros(gt.shape,bool);mask[45:471,41:601]=True;mask&=np.isfinite(gt)&(gt>0.001)&(gt<10)
 assert np.isfinite(pred).all() and mask.any()
 p=np.clip(pred,0.001,10)[mask].astype(np.float64);g=gt[mask].astype(np.float64)
 return dict(absrel=float(np.mean(np.abs(p-g)/g)),rmse_m=float(np.sqrt(np.mean((p-g)**2))),delta1=float(np.mean(np.maximum(p/g,g/p)<1.25)),valid_pixels=int(mask.sum()))
with h5py.File(DATA/'nyu_depth_v2_labeled.mat','r') as data,h5py.File(OUT/'predictions.h5','w') as saved:
 ds=saved.create_dataset('depth_m',(654,480,640),dtype='f4',chunks=(1,480,640),compression='gzip',compression_opts=1)
 saved.create_dataset('nyu_index_0based',data=indices)
 saved.attrs['meaning']='Raw unaligned metric prediction in meters; clipping applied only during evaluation'
 rgb=data['images'][int(indices[0])].transpose(2,1,0).copy();x=torch.from_numpy(rgb).permute(2,0,1).cuda()
 with torch.inference_mode():model.infer(x)
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 for j,i in enumerate(indices):
  rgb=data['images'][int(i)].transpose(2,1,0).copy();gt=data['depths'][int(i)].T
  x=torch.from_numpy(rgb).permute(2,0,1).cuda();torch.cuda.synchronize();t=time.perf_counter()
  with torch.inference_mode():output=model.infer(x)
  torch.cuda.synchronize();elapsed=time.perf_counter()-t
  pred=output['depth'].float().squeeze().cpu().numpy()
  if pred.shape!=(480,640):pred=cv2.resize(pred,(640,480),interpolation=cv2.INTER_LINEAR)
  assert pred.shape==gt.shape==(480,640)
  ds[j]=pred;row=dict(test_position=j,nyu_index_0based=int(i),**metrics(pred,gt),inference_seconds=elapsed);rows.append(row)
  if j==0 or (j+1)%25==0:print(json.dumps({'done':j+1,**row}),flush=True)
  del output,x
 peak=torch.cuda.max_memory_allocated()/2**20
with open(OUT/'per_image_metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary={'images':len(rows),'model':'UniDepthV2 ViT-S','weights':str(WEIGHTS),'rgb_only':True,'scale_alignment':False,'metrics':{k:float(np.mean([r[k] for r in rows])) for k in ['absrel','rmse_m','delta1']},'efficiency':{'mean_inference_seconds':float(np.mean([r['inference_seconds'] for r in rows])),'peak_gpu_allocated_mb':peak,'timing':'one warmup excluded; CUDA synchronized; excludes file IO and CPU preprocessing; batch=1','precision':'official infer FP16 autocast','hardware':torch.cuda.get_device_name(0),'cpu':platform.processor(),'torch':torch.__version__},'input_rgb_shape':[480,640,3],'encoder_input_shapes':[list(s) for s in sorted(shapes)],'resolution_level':'unset; official default pixel bounds [200000,600000]','protocol':{'crop':'[45:471,41:601]','gt_range':'0.001 < gt < 10 meters','prediction_clip':[0.001,10],'aggregation':'equal-weight per-image means over official 654 test indices','delta1':'max(pred/gt,gt/pred)<1.25'},'source_commit':subprocess.check_output(['git','-C',str(ROOT/'third_party/UniDepth'),'rev-parse','HEAD'],text=True).strip()}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
