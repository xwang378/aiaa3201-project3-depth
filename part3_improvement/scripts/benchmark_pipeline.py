"""Dev-only execution-layout screen and true model-compute pipeline profiling.
Preserves frozen models and pixel resolution; never reads test data or GT.
"""
from pathlib import Path
import os, sys, json, time, hashlib, gc
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('WANDB_MODE','disabled')
import numpy as np
import torch,h5py
from scipy.io import loadmat
from train_residual_refiner import make_model
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'part3_improvement/results/pipeline_efficiency_v1'
torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True

def main():
 OUT.mkdir(parents=True,exist_ok=False)
 final=ROOT/'part3_improvement/results/scene_cv_5fold/fused_refiner_v2/final_model'
 frozen=json.loads((final/'frozen.json').read_text());scale=frozen['initial_scalar']
 for m in frozen['models']:assert hashlib.sha256((final/m['file']).read_bytes()).hexdigest()==m['sha256']
 sys.path.insert(0,str(ROOT/'third_party/UniDepth'));from unidepth.models import UniDepthV2
 base=UniDepthV2.from_pretrained('/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14',local_files_only=True).cuda().eval()
 data=Path('/data/disk1/shared/aiaa3201/project3_depth');idx=loadmat(data/'splits.mat')['trainNdxs'].reshape(-1).astype(int)-1
 positions=np.linspace(0,794,12,dtype=int);inputs=[]
 with h5py.File(data/'nyu_depth_v2_labeled.mat','r') as f:
  for p in positions:inputs.append(torch.from_numpy(f['images'][int(idx[p])].transpose(2,1,0).copy()).permute(2,0,1))
 results={};reference=[];base_shapes=[]
 def run(x,variant,models):
  if variant=='baseline':return base.infer(x)['depth'].float()
  if variant=='serial':
   d0=base.infer(x)['depth'].float();df=base.infer(x.flip(-1))['depth'].float().flip(-1)
  else:
   d=base.infer(torch.stack([x,x.flip(-1)]))['depth'].float();d0=d[0:1];df=d[1:2].flip(-1)
  raw=torch.exp(.5*(d0.log()+df.log()));rgb=x[None].float()/255
  deltas=[]
  with torch.autocast('cuda',dtype=torch.float16):
   for model in models:
    if variant=='serial':
     _,a=model(rgb,raw);_,b=model(rgb.flip(-1),raw.flip(-1));delta=.5*(a+b.flip(-1))
    else:
     rr=torch.cat([rgb,rgb.flip(-1)]);dd=torch.cat([raw,raw.flip(-1)])
     if variant=='batched_channels_last':rr=rr.contiguous(memory_format=torch.channels_last);dd=dd.contiguous(memory_format=torch.channels_last)
     _,z=model(rr,dd);delta=.5*(z[0:1]+z[1:2].flip(-1))
    deltas.append(delta.float())
  return raw*float(scale)*torch.exp(torch.stack(deltas).mean(0))
 with torch.inference_mode():
  for variant in ['baseline','serial','batched_flip','batched_channels_last']:
   models=[]
   if variant!='baseline':
    for record in frozen['models']:
     m=make_model(scale).cuda().eval();m.load_state_dict(torch.load(final/record['file'],map_location='cpu',weights_only=False)['state_dict'])
     if variant=='batched_channels_last':m=m.to(memory_format=torch.channels_last)
     models.append(m)
   x=inputs[0].cuda()
   for _ in range(3):warm=run(x,variant,models)
   torch.cuda.synchronize();del warm,x;gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
   times=[];diff=[];pred=[]
   for rep in range(2):
    for i,cpu in enumerate(inputs):
     x=cpu.cuda();torch.cuda.synchronize();t=time.perf_counter();y=run(x,variant,models);torch.cuda.synchronize();times.append((time.perf_counter()-t)*1000)
     arr=y.squeeze().cpu().numpy()
     assert arr.shape==(480,640) and np.isfinite(arr).all() and (arr>0).all()
     if rep==0:
      if variant=='serial':reference.append(arr.copy())
      elif variant!='baseline':diff.append({'position':int(positions[i]),'mean_relative_difference':float(np.mean(np.abs(arr-reference[i])/reference[i])),'max_relative_difference':float(np.max(np.abs(arr-reference[i])/reference[i]))})
     del y,x
   results[variant]={'mean_ms':float(np.mean(times)),'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),
       'gpu_peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'repetitions':2,'images_per_repeat':12,'warmups':3,'development_prediction_checks':diff}
   print('PIPELINE_PROFILE',variant,json.dumps(results[variant]),flush=True)
   del models;gc.collect();torch.cuda.empty_cache()
 eligible=['serial']+[k for k in ['batched_flip','batched_channels_last'] if max(r['mean_relative_difference'] for r in results[k]['development_prediction_checks'])<.001 and max(r['max_relative_difference'] for r in results[k]['development_prediction_checks'])<.01]
 selected=min(eligible,key=lambda k:results[k]['median_ms'])
 summary={'scope':'Entire model compute: official UniDepthV2 RGB-only infer incl preprocessing/postprocessing, two orientations where specified, then selected two-member refiner ensemble. Excludes file I/O, loading, host-device transfers, metrics and rendering.',
 'results':results,'selected_execution':selected,'selection':'Fastest median on 12 fixed development RGB images, subject to <=0.1% mean and <=1% maximum per-pixel relative numerical deviation from serial. This is an execution screen, not proof of full-test numerical identity.',
 'fit_or_test_evaluation':False,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'precision':'Official UniDepthV2 infer FP16; refiner FP16 autocast, FP32 log-depth fusion','original_rgb_shape':[3,480,640],
 'base_shape_constraints':base.shape_constraints,'resolution_setting':'Official default unchanged; same RGB-only preprocessing as original experiment',
 'refiner_model_hashes':frozen['models'],'frozen_record_sha256':hashlib.sha256((final/'frozen.json').read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'development_positions':positions.tolist(),'nyu_indices_0based':[int(idx[p]) for p in positions],
 'limitations':['Shared GPU contention can affect latency; measure representative medians and p95.','No resolution or network-weight change. Batched execution can change FP16 roundoff.','Peak is measured within each candidate, never summed from independent stages.']}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print('EFFICIENCY COMPLETE',selected,flush=True)
if __name__=='__main__':main()
