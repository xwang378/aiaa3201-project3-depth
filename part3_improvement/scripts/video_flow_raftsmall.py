"""Fixed confidence-gated temporal fusion; no video depth GT, training or scale alignment."""
from pathlib import Path
import cv2, numpy as np, json, time, hashlib, csv
import torch
torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'part3_improvement/results/video_flow_v3_raftsmall'
SOURCE=Path('/data/disk1/shared/aiaa3201/project3_depth/davis_rollercoaster.mp4')
PARAMS={'pyr_scale':.5,'levels':4,'winsize':21,'iterations':3,'poly_n':7,'poly_sigma':1.5,'flags':0}
FLOW_GATE_PX=1.5; PHOTO_GATE=25.; MAX_DEPTH_DISAGREEMENT=.15; STRENGTH=.35
cv2.setNumThreads(4)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savej(p,x):p.write_text(json.dumps(x,indent=2))
def warp(x,m):return cv2.remap(x,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def edge(x):return cv2.magnitude(cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3))
def draw(depth,lo,hi):return cv2.applyColorMap(np.uint8(np.clip((depth-lo)/max(hi-lo,1e-6),0,1)*255),cv2.COLORMAP_TURBO)
def main():
 OUT.mkdir(parents=True,exist_ok=False);tall=time.perf_counter()
 cap=cv2.VideoCapture(str(SOURCE));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
 for _ in range(100):
  ok,f=cap.read()
  if not ok:break
  h,w=f.shape[:2];s=min(1,640/max(h,w));frames.append(cv2.resize(f,(round(w*s),round(h*s))))
 cap.release();frames=np.stack(frames);n,h,w=frames.shape[:3];assert 1<n<=100
 inp=ROOT/'part1_baseline/results/video'
 depths={k:np.load(inp/f'{k}.npz')['depths'].astype(np.float32) for k in ['framewise','video']}
 for x in depths.values():assert x.shape==(n,h,w) and np.isfinite(x).all()
 protocol={'frames':n,'fps':fps,'shape':[h,w],'clip_sha256':sha(SOURCE),'code_sha256':sha(__file__),'opencv':cv2.__version__,
 'source_cache_sha256':{k:sha(inp/f'{k}.npz') for k in depths},'flow':PARAMS,'operational_flow_resolution_scale':1.0,'flow_model':'torchvision RAFT-Small C_T_V2','flow_updates':12,'flow_precision':'FP32','flow_batch_size':2,'evaluation_flow_resolution_scale':1.0,'forward_backward_gate_px':FLOW_GATE_PX,'photometric_gate_0_255':PHOTO_GATE,
 'depth_disagreement_gate_fraction_of_baseline_clip_range':MAX_DEPTH_DISAGREEMENT,'neighbor_strength':STRENGTH,
 'fusion':'Symmetric offline neighboring raw predictions, FB + photometric confidence, depth disagreement and edge attenuation; no recursive accumulation',
 'normalization':'Each improved method uses its unchanged baseline min/max over all frames; never per-frame normalization',
 'evaluation':'No depth GT. Flow-warp residual is only a temporal-consistency proxy; report fidelity and edge changes to expose oversmoothing.',
 'selection':'One predetermined conservative method, no proxy-only parameter search',
 'teacher_frame_rule':'First100 if available, otherwise all; source contains70 frames.',
 'sources':['https://docs.opencv.org/doc/doxygen/html/dc/d6b/group__video__track.html','https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.optical_flow.raft_small.html']}
 savej(OUT/'protocol.json',protocol)
 yy,xx=np.mgrid[:h,:w].astype(np.float32);grid=np.stack([xx,yy],-1)
 gray=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
 from torchvision.models.optical_flow import raft_small,Raft_Small_Weights
 assert h%8==0 and w%8==0 and torch.cuda.is_available()
 weights=Raft_Small_Weights.C_T_V2;transform=weights.transforms()
 raft=raft_small(weights=weights,progress=True).cuda().eval()
 protocol['flow_checkpoint_url']=weights.url
 checkpoint=Path(torch.hub.get_dir())/'checkpoints'/weights.url.rsplit('/',1)[-1]
 protocol['flow_checkpoint_sha256']=sha(checkpoint)
 protocol['gpu']=torch.cuda.get_device_name(0);protocol['torch']=torch.__version__
 savej(OUT/'protocol.json',protocol)
 @torch.inference_mode()
 def pair(i):
  a=torch.from_numpy(cv2.cvtColor(frames[i],cv2.COLOR_BGR2RGB).copy()).permute(2,0,1)
  b=torch.from_numpy(cv2.cvtColor(frames[i+1],cv2.COLOR_BGR2RGB).copy()).permute(2,0,1)
  x,y=transform(torch.stack([a,b]).cuda(),torch.stack([b,a]).cuda())
  flows=raft(x,y,num_flow_updates=12)[-1].float()
  cpu=flows.permute(0,2,3,1).cpu().numpy().copy()
  assert np.isfinite(cpu).all()
  return cpu[0],cpu[1]
 for _ in range(3):warm=pair(0)
 torch.cuda.synchronize();del warm;torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 flows=[];pairtimes=[];tflow=time.perf_counter()
 for i in range(n-1):
  t=time.perf_counter();f,b=pair(i);pairtimes.append((time.perf_counter()-t)*1000);flows.append((f,b))
  if (i+1)%10==0:print('RAFT flow pairs',i+1,'/',n-1,flush=True)
 flowsec=time.perf_counter()-tflow;flowpeak=torch.cuda.max_memory_allocated()/2**20
 del raft;torch.cuda.empty_cache()
 # For target i, sample neighbor at grid + target-to-neighbor flow.
 maps=[]
 for i in range(n):
  neighbors=[]
  for j,f,back in ([(i-1,flows[i-1][1],flows[i-1][0])] if i else [])+([(i+1,flows[i][0],flows[i][1])] if i<n-1 else []):
   m=grid+f;inside=(m[...,0]>=0)&(m[...,0]<=w-1)&(m[...,1]>=0)&(m[...,1]<=h-1)
   fb=np.linalg.norm(f+warp(back,m),axis=-1)
   photo=np.mean(np.abs(frames[i].astype(np.float32)-warp(frames[j].astype(np.float32),m)),axis=-1)
   valid=inside&(fb<FLOW_GATE_PX)&(photo<PHOTO_GATE)
   conf=np.exp(-.5*(fb/FLOW_GATE_PX)**2-.5*(photo/PHOTO_GATE)**2)*valid
   neighbors.append((j,m,valid,conf))
  maps.append(neighbors)
 del flows
 # Full-resolution RGB/flow evaluation masks fixed to v1's definition, independent of operational flow.
 eval_start=time.perf_counter();evalmaps=[[] for _ in range(n)]
 for i in range(1,n):
  f=cv2.calcOpticalFlowFarneback(gray[i-1],gray[i],None,**PARAMS)
  b=cv2.calcOpticalFlowFarneback(gray[i],gray[i-1],None,**PARAMS)
  m=grid+b;inside=(m[...,0]>=0)&(m[...,0]<=w-1)&(m[...,1]>=0)&(m[...,1]<=h-1)
  fb=np.linalg.norm(b+warp(f,m),axis=-1)
  photo=np.mean(np.abs(frames[i].astype(np.float32)-warp(frames[i-1].astype(np.float32),m)),axis=-1)
  valid=inside&(fb<FLOW_GATE_PX)&(photo<PHOTO_GATE)
  evalmaps[i]=[(i-1,m,valid,None)]
 eval_seconds=time.perf_counter()-eval_start
 outputs={};timings={};rows=[]
 for method,x in depths.items():
  lo,hi=float(x.min()),float(x.max());span=max(hi-lo,1e-6);y=np.empty_like(x);t=time.perf_counter()
  for i in range(n):
   numerator=x[i].copy();denom=np.ones((h,w),np.float32)
   # Attenuate propagation near a current depth discontinuity; fixed per-clip units.
   attenuation=np.exp(-edge(x[i])/max(.1*span,1e-6))
   for j,m,valid,conf in maps[i]:
    z=warp(x[j],m);agree=np.abs(z-x[i])<MAX_DEPTH_DISAGREEMENT*span
    weight=STRENGTH*conf*agree*attenuation
    numerator+=weight*z;denom+=weight
   y[i]=numerator/denom
  timings[method]=time.perf_counter()-t;outputs[method]=y
  np.savez_compressed(OUT/f'{method}_refined.npz',depths=y)
  diffs=[];proxy0=[];proxy1=[];cover=[];edge0=[];edge1=[]
  for i in range(n):
   diffs.append(float(np.mean(np.abs(y[i]-x[i]))/span));edge0.append(float(edge(x[i]).mean()/span));edge1.append(float(edge(y[i]).mean()/span))
   if i:
    j,m,valid,conf=evalmaps[i][0];assert j==i-1
    # Fixed RGB/flow-only evaluation mask, independent of either method's depth.
    cover.append(float(valid.mean()))
    if valid.any():
     proxy0.append(float(np.abs(x[i]-warp(x[j],m))[valid].mean()/span))
     proxy1.append(float(np.abs(y[i]-warp(y[j],m))[valid].mean()/span))
  row={'method':method,'frames':n,'flow_consistency_proxy_original':float(np.mean(proxy0)),'flow_consistency_proxy_refined':float(np.mean(proxy1)),
       'rgb_flow_mask_fraction':float(np.mean(cover)),'normalized_change_from_baseline':float(np.mean(diffs)),
       'mean_sobel_magnitude_original':float(np.mean(edge0)),'mean_sobel_magnitude_refined':float(np.mean(edge1)),
       'flow_seconds_shared':flowsec,'fusion_seconds':timings[method],'amortized_flow_and_fusion_ms_per_frame':1000*(flowsec+timings[method])/n,
       'baseline_normalization_min_max':[lo,hi]}
  rows.append(row);print('VIDEO PROXY',json.dumps(row),flush=True)
 width=w*3;writer=cv2.VideoWriter(str(OUT/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,2*(h+38)))
 assert writer.isOpened();sample=[0,17,34,51,n-1]
 for i,f in enumerate(frames):
  bands=[]
  for method in ['framewise','video']:
   lo,hi=float(depths[method].min()),float(depths[method].max())
   band=np.zeros((h+38,width,3),np.uint8);band[38:]=np.hstack([f,draw(depths[method][i],lo,hi),draw(outputs[method][i],lo,hi)])
   for col,label in enumerate(['RGB',method+' relative depth','Flow fusion: same color scale']):cv2.putText(band,label,(col*w+8,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
   bands.append(band)
  canvas=np.vstack(bands);writer.write(canvas)
  if i in sample:cv2.imwrite(str(OUT/f'frame_{i:03d}.jpg'),canvas)
 writer.release();check=cv2.VideoCapture(str(OUT/'comparison.mp4'));count=0
 while True:
  ok,_=check.read()
  if not ok:break
  count+=1
 check.release();assert count==n
 summary={'protocol':protocol,'proxy_results':rows,'flow_seconds':flowsec,'total_wall_seconds_including_encoding':time.perf_counter()-tall,
 'evaluation_only_full_resolution_flow_seconds_excluded_from_operational_timing':eval_seconds,'verified_output_frames':count,'runtime_scope':'RAFT FP32 GPU flow plus CPU fusion. Includes pair host transfers and flow CPU output; excludes model loading, warmups, unchanged depth inference, evaluation-only full-res Farneback and encoding. Not full depth-pipeline latency.','raft_peak_allocated_mib':flowpeak,'raft_mean_ms_per_bidirectional_pair':float(np.mean(pairtimes)),'raft_median_ms_per_bidirectional_pair':float(np.median(pairtimes)),'raft_p95_ms_per_bidirectional_pair':float(np.percentile(pairtimes,95)),
 'limitations':['No video depth ground truth; temporal proxy cannot establish metric depth accuracy.','RAFT flow can fail at occlusions or on repeated structures; rejected warps use current raw depth. No annotated flow/depth is available here.','Symmetric fusion is offline and uses next frame.','Less temporal change can result from smoothing; inspect edge fidelity and motion artifacts.']}
 reference=json.loads((ROOT/'part3_improvement/results/video_flow_v1/summary.json').read_text())
 for row,ref in zip(rows,reference['proxy_results']):
  assert row['method']==ref['method'] and np.isclose(row['flow_consistency_proxy_original'],ref['flow_consistency_proxy_original'],atol=1e-10)
  row['full_resolution_fusion_proxy']=ref['flow_consistency_proxy_refined']
  row['full_resolution_operational_ms_per_frame']=ref['amortized_flow_and_fusion_ms_per_frame']
 summary['comparison']='RAFT and Farneback candidates use identical full-resolution Farneback/RGB confidence masks and baseline normalization for proxy evaluation. Operational RAFT confidence gates fusion separately; the fixed evaluation flow is not ground truth and may favor its own flow errors. Evaluation-only full flow excluded from deploy timing.'
 savej(OUT/'summary.json',summary);print('VIDEO COMPLETE',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
