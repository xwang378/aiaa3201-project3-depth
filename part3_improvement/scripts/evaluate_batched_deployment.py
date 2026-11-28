"""Freeze dev-selected execution layout, then evaluate its full RGB-only pipeline once."""
from pathlib import Path
import os,sys,json,time,csv,hashlib,gc
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('WANDB_MODE','disabled')
import numpy as np,torch,h5py
from scipy.io import loadmat
from train_residual_refiner import make_model
from scene_cv_absrel_scale import metrics,vectors
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'part3_improvement/results/deployment_batched_v1'
torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def score(d,g):
 p,t=vectors(d,g);return metrics(p,t,1.)
def main():
 OUT.mkdir(parents=True,exist_ok=False)
 profile=ROOT/'part3_improvement/results/pipeline_efficiency_v1/summary.json';p=json.loads(profile.read_text());assert p['selected_execution']=='batched_flip'
 final=ROOT/'part3_improvement/results/scene_cv_5fold/fused_refiner_v2/final_model';freeze=final/'frozen.json';frozen=json.loads(freeze.read_text());scale=frozen['initial_scalar']
 assert digest(freeze)==p['frozen_record_sha256']
 for m in frozen['models']:assert digest(final/m['file'])==m['sha256']
 record={'status':'Execution layout frozen before its complete test evaluation','variant':'batched_flip','profile_sha256':digest(profile),'model_freeze_sha256':digest(freeze),'models':frozen['models'],'code_sha256':digest(__file__),
 'selection':'Execution speed only on twelve development RGBs, with predetermined prediction-difference tolerance; no test GT selection','fit_or_test_supervision_used':False,
 'inference':'Batch original+flipped UniDepthV2 infer; geometric base depth mean; batch both orientations in each fixed refiner; geometric mean of fixed epoch12 and epoch24 outputs',
 'precision':'Official UniDepth FP16 and refiner FP16 autocast; FP32 depth fusion','shape':[480,640],'preprocessing':'Official infer(rgb), RGB only, unchanged resolution bounds',
 'history':'Earlier fused-refiner test was inspected; this is an execution-layout optimization under development-only speed/numerical checks.'}
 (OUT/'frozen.json').write_text(json.dumps(record,indent=2));fhash=digest(OUT/'frozen.json')
 sys.path.insert(0,str(ROOT/'third_party/UniDepth'));from unidepth.models import UniDepthV2
 base=UniDepthV2.from_pretrained('/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14',local_files_only=True).cuda().eval();models=[]
 for m in frozen['models']:
  net=make_model(scale).cuda().eval();net.load_state_dict(torch.load(final/m['file'],map_location='cpu',weights_only=False)['state_dict']);models.append(net)
 def infer(x):
  d=base.infer(torch.stack([x,x.flip(-1)]))['depth'].float();raw=torch.exp(.5*(d[0:1].log()+d[1:2].flip(-1).log()));rgb=x[None].float()/255
  rr=torch.cat([rgb,rgb.flip(-1)]);dd=torch.cat([raw,raw.flip(-1)]);deltas=[]
  with torch.autocast('cuda',dtype=torch.float16):
   for net in models:
    _,z=net(rr,dd);deltas.append(.5*(z[0:1]+z[1:2].flip(-1)))
  return raw*float(scale)*torch.exp(torch.stack(deltas).float().mean(0))
 data=Path('/data/disk1/shared/aiaa3201/project3_depth');idx=loadmat(data/'splits.mat')['testNdxs'].reshape(-1).astype(np.int64)-1;assert len(idx)==654 and len(set(idx.tolist()))==654
 olddir=ROOT/'part3_improvement/results/scene_cv_5fold/fused_refiner_v2/test';old=json.loads((olddir/'test_summary.json').read_text())
 rows=[];tb=[];tn=[]
 with h5py.File(data/'nyu_depth_v2_labeled.mat','r') as src,h5py.File(olddir/'predictions.h5','r') as ref,h5py.File(OUT/'predictions.h5','w') as dst:
  assert np.array_equal(ref['nyu_index_0based'][:],idx)
  dst.create_dataset('nyu_index_0based',data=idx);dst.create_dataset('done',data=np.zeros(654,bool));dst.attrs['complete']=False;dst.attrs['frozen_record_sha256']=fhash
  z=dst.create_dataset('depth_m',(654,480,640),dtype='f4',chunks=(1,480,640),compression='gzip',compression_opts=1)
  bsave=dst.create_dataset('fresh_baseline_depth_m',(654,480,640),dtype='f4',chunks=(1,480,640),compression='gzip',compression_opts=1)
  with torch.inference_mode():
   x=torch.from_numpy(src['images'][int(idx[0])].transpose(2,1,0).copy()).permute(2,0,1).cuda()
   for _ in range(3):a=base.infer(x);b=infer(x)
   torch.cuda.synchronize();del a,b,x;gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
   for pos,i in enumerate(idx):
    rgb=src['images'][int(i)].transpose(2,1,0).copy();x=torch.from_numpy(rgb).permute(2,0,1).cuda();torch.cuda.synchronize()
    t=time.perf_counter();raw=base.infer(x)['depth'].float();torch.cuda.synchronize();tb.append((time.perf_counter()-t)*1000);base_np=raw.squeeze().cpu().numpy();del raw
    torch.cuda.synchronize();t=time.perf_counter();pred=infer(x);torch.cuda.synchronize();tn.append((time.perf_counter()-t)*1000);new=pred.squeeze().cpu().numpy();del pred,x
    assert new.shape==base_np.shape==(480,640) and np.isfinite(new).all() and np.isfinite(base_np).all() and (new>0).all()
    g=src['depths'][int(i)].T;row={'test_position':pos,'nyu_index_0based':int(i)}
    for name,d in [('fresh_baseline',base_np),('optimized',new)]:row.update({f'{name}_{k}':v for k,v in score(d,g).items()})
    olddepth=ref['depth_m'][pos];row['mean_relative_difference_from_frozen_cached_pipeline']=float(np.mean(np.abs(new-olddepth)/np.maximum(olddepth,.001)))
    rows.append(row);z[pos]=new;bsave[pos]=base_np;dst['done'][pos]=True
    if (pos+1)%100==0 or pos==653:dst.flush();print('DEPLOYMENT',pos+1,'/654',flush=True)
  assert digest(OUT/'frozen.json')==fhash
  dst.attrs['complete']=True;dst.flush()
 results={name:{k:float(np.mean([r[f'{name}_{k}'] for r in rows])) for k in ['absrel','rmse_m','delta1']} for name in ['fresh_baseline','optimized']}
 summary={'experiment':'deployment_batched_v1','images':654,'results':results,'previous_frozen_cached_test':old['refined'],
 'absrel_reduction_vs_fresh_baseline_percent':100*(1-results['optimized']['absrel']/results['fresh_baseline']['absrel']),
 'absrel_reduction_vs_original_teammate_baseline_percent':100*(1-results['optimized']['absrel']/old['baseline']['absrel']),
 'mean_relative_prediction_difference_vs_previous_cached':float(np.mean([r['mean_relative_difference_from_frozen_cached_pipeline'] for r in rows])),
 'efficiency':{name:{'mean_ms':float(np.mean(t)),'median_ms':float(np.median(t)),'p95_ms':float(np.percentile(t,95))} for name,t in [('fresh_baseline',tb),('optimized_full_pipeline',tn)]},
 'peak_gpu_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
 'timing_scope':'Complete GPU model compute including official preprocessing/postprocess and refinement. Excludes model loading, disk I/O, host transfers, metric computation and rendering. Both base and heads are resident for this test; use dev profile for separately loaded baseline memory.',
 'protocol':{'crop':'[45:471,41:601]','gt_range_m_exclusive':[.001,10],'clip_m':[.001,10],'aggregation':'Equal image averages, all654 official test images','test_fitting_or_selection':False},
 'frozen_record_sha256':fhash,'prediction_sha256':digest(OUT/'predictions.h5'),'history':record['history']}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
 with (OUT/'per_image.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('DEPLOYMENT_COMPLETE',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
