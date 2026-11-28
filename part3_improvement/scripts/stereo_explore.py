"""Bounded scene-family-held-out stereo exploration. Does not overwrite baseline."""
from pathlib import Path
import os, sys, json, csv, time, hashlib, re
ROOT=Path(__file__).resolve().parents[2]
extra=ROOT/'part3_improvement/runtime/cvcontrib'
if extra.is_dir(): sys.path.insert(0,str(extra))
import cv2
import numpy as np
cv2.setNumThreads(4)
DATA=Path('/data/disk1/shared/aiaa3201/project3_depth/MiddEval3/trainingQ')
OUT=ROOT/'part3_improvement/results/stereo_explore_v1'
CANDIDATES={
 'baseline':dict(color=False,block=5,wls=None,median=False),
 'gray3':dict(color=False,block=3,wls=None,median=False),
 'color3':dict(color=True,block=3,wls=None,median=False),
 'color5':dict(color=True,block=5,wls=None,median=False),
 'median3':dict(color=False,block=5,wls=None,median=True),
 'wls1000':dict(color=False,block=5,wls=1000,median=False),
 'wls8000':dict(color=False,block=5,wls=8000,median=False),
 'color3_wls8000':dict(color=True,block=3,wls=8000,median=False)}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savej(p,x):p.write_text(json.dumps(x,indent=2))
def family(s):return {'MotorcycleE':'Motorcycle','PianoL':'Piano','PlaytableP':'Playtable'}.get(s,s)
def pfm(p):
 with open(p,'rb') as f:
  assert f.readline().strip()==b'Pf';w,h=map(int,f.readline().split());s=float(f.readline())
  return np.flipud(np.fromfile(f,dtype='<f4' if s<0 else '>f4').reshape(h,w))
def load(s):
 p=DATA/s;l=cv2.imread(str(p/'im0.png'));r=cv2.imread(str(p/'im1.png'));txt=(p/'calib.txt').read_text()
 vals={k:float(re.search(r'^'+k+r'=(.*)$',txt,re.M)[1]) for k in ['ndisp','doffs','baseline']}
 vals['focal']=float(re.search(r'cam0=\[([\d.]+)',txt)[1]);return l,r,vals,pfm(p/'disp0GT.pfm')
def valid(d,c):return np.isfinite(d)&(d>0)&(d+c['doffs']>0)
def predict(l,r,c,spec):
 b=spec['block'];channels=3 if spec['color'] else 1
 a,z=(l,r) if spec['color'] else (cv2.cvtColor(l,cv2.COLOR_BGR2GRAY),cv2.cvtColor(r,cv2.COLOR_BGR2GRAY))
 m=cv2.StereoSGBM_create(minDisparity=0,numDisparities=int(np.ceil(c['ndisp']/16)*16),blockSize=b,P1=8*channels*b*b,P2=32*channels*b*b,disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
 raw=m.compute(a,z)
 if spec['wls']:
  right=cv2.ximgproc.createRightMatcher(m).compute(z,a)
  filt=cv2.ximgproc.createDisparityWLSFilterGeneric(True)
  filt.setLambda(spec['wls']);filt.setSigmaColor(1.5);filt.setLRCthresh(24);filt.setDepthDiscontinuityRadius(b)
  # Explicit valid stereo ROI avoids treating unmatchable left border as reliable.
  roi=cv2.getValidDisparityROI((0,0,l.shape[1],l.shape[0]),(0,0,l.shape[1],l.shape[0]),0,m.getNumDisparities(),b)
  d=filt.filter(raw,l,disparity_map_right=right,ROI=roi).astype(np.float32)/16
 else:d=raw.astype(np.float32)/16
 if spec['median']:
  med=cv2.medianBlur(d,3);v=valid(d,c)&valid(med,c);d=np.where(v,med,d)
 return d

def metrics(s,name,d,gt,c,base):
 g=np.isfinite(gt)&(gt>0);v=valid(d,c);bv=valid(base,c);both=g&v;common=g&v&bv
 err=np.abs(d-gt);be=np.abs(base-gt)
 return dict(scene=s,family=family(s),method=name,mae_px=float(err[both].mean()),valid_fraction=float(both.sum()/g.sum()),
 common_mae_px=float(err[common].mean()),baseline_common_mae_px=float(be[common].mean()),
 bad2_all_gt_fraction=float(((~v)|(err>2))[g].mean()),
 capped_error_with_invalid20_px=float(np.where(v,np.minimum(err,20),20)[g].mean()),
 gt_pixels=int(g.sum()),valid_pixels=int(both.sum()),error_sum=float(err[both].sum()))
def aggregate(rows):
 keys=['mae_px','valid_fraction','common_mae_px','baseline_common_mae_px','bad2_all_gt_fraction','capped_error_with_invalid20_px','seconds']
 return {k:float(np.mean([r[k] for r in rows])) for k in keys}|{'scenes':len(rows),'pooled_mae_px':sum(r['error_sum'] for r in rows)/sum(r['valid_pixels'] for r in rows)}
def color(d,v,maxv):
 x=cv2.applyColorMap(np.uint8(np.clip(np.nan_to_num(d)/maxv,0,1)*255),cv2.COLORMAP_TURBO);x[~v]=0;return x

def main():
 OUT.mkdir(parents=True,exist_ok=False)
 scenes=sorted(p.name for p in DATA.iterdir() if p.is_dir());assert len(scenes)==15
 groups=sorted(set(map(family,scenes)));np.random.default_rng(42).shuffle(groups)
 fitgroups=set(groups[:8]);cal=[s for s in scenes if family(s) in fitgroups];held=[s for s in scenes if s not in cal]
 spec={'split':{'calibration':cal,'held_out':held,'grouping':'Keep lighting/exposure versions in same scene family; lexicographic family sort, PCG64(42) shuffle, first 8 families calibration'},
 'candidates':CANDIDATES,'selection':'Calibration mean-scene capped absolute disparity error (cap20px, invalid costs20px); ties fewer operations then name',
 'invalid_rule':'nonfinite or disparity<=0 or disparity+doffs<=0',
 'caveat':'15 public Middlebury trainQ scenes only. Calibration scores select settings; held-out scores are separate. No benchmark-test claim.',
 'code_sha256':sha(__file__),'opencv':cv2.__version__,'cpu_threads':4,'sources':['https://docs.opencv.org/4.10.0/d9/d51/classcv_1_1ximgproc_1_1DisparityWLSFilter.html']}
 savej(OUT/'protocol.json',spec);print('FIXED STEREO SPLIT',spec['split'],flush=True)
 active={k:v for k,v in CANDIDATES.items() if not v['wls'] or hasattr(cv2,'ximgproc')}
 rows=[];preds={};sources={};reproduction=[]
 for s in cal:
  l,r,c,gt=load(s);sources[s]=(l,r,c,gt)
  base=np.load(ROOT/f'part1_baseline/results/stereo/{s}/prediction.npz')['disparity']
  preds[s]={}
  for name,opts in active.items():
   t=time.perf_counter();d=predict(l,r,c,opts);dt=time.perf_counter()-t;preds[s][name]=d
   row=metrics(s,name,d,gt,c,base)|{'seconds':dt,'split':'calibration'};rows.append(row)
   if name=='baseline':reproduction.append({'scene':s,'max_difference_px':float(np.max(np.abs(d-base)))})
   print(s,name,'MAE',round(row['mae_px'],5),'coverage',round(row['valid_fraction'],5),'capped20',round(row['capped_error_with_invalid20_px'],5),flush=True)
 scores={k:aggregate([r for r in rows if r['method']==k]) for k in active}
 chosen=min(scores,key=lambda k:(scores[k]['capped_error_with_invalid20_px'],bool(active[k]['wls'])+bool(active[k]['median']),k))
 frozen={'selected':chosen,'calibration_scores':scores,'protocol_sha256':sha(OUT/'protocol.json'),'test_data_used_for_selection':False}
 savej(OUT/'frozen.json',frozen);print('FROZEN STEREO',chosen,flush=True)
 finalrows=[]
 for s in scenes:
  l,r,c,gt=sources.get(s) or load(s)
  cached=np.load(ROOT/f'part1_baseline/results/stereo/{s}/prediction.npz')['disparity']
  for name in dict.fromkeys(['baseline',chosen]):
   times=[]
   for _ in range(3):
    t=time.perf_counter();d=predict(l,r,c,active[name]);times.append(time.perf_counter()-t)
   if name=='baseline':reproduction.append({'scene':s,'max_difference_px':float(np.max(np.abs(d-cached)))})
   row=metrics(s,name,d,gt,c,cached)|{'seconds':float(np.median(times)),'split':'calibration' if s in cal else 'held_out'}
   finalrows.append(row)
   if name==chosen:
    dest=OUT/s;dest.mkdir();v=valid(d,c);depth=np.full(d.shape,np.nan,np.float32);depth[v]=c['focal']*c['baseline']/(d[v]+c['doffs'])/1000
    np.savez_compressed(dest/'prediction.npz',disparity=d,depth_m=depth,valid=v)
    gtmask=np.isfinite(gt)&(gt>0);err=np.abs(d-gt);baseerr=np.abs(cached-gt)
    panel=np.hstack([l,color(cached,valid(cached,c),c['ndisp']),color(d,v,c['ndisp']),color(baseerr,gtmask&valid(cached,c),10),color(err,gtmask&v,10)])
    cv2.imwrite(str(dest/'comparison.jpg'),panel);cv2.imwrite(str(dest/'invalid.png'),np.uint8(~v)*255)
 for filename,items in [('calibration_candidates.csv',rows),('final_per_scene.csv',finalrows)]:
  with (OUT/filename).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
 summary={'selected':chosen,'protocol':spec,'reproduction':reproduction,'timing':'CPU four threads; median of three complete matcher/filter runs per scene; excludes I/O',
 'results':{split:{k:aggregate([r for r in finalrows if r['method']==k and (split=='all_15' or r['split']==split)]) for k in dict.fromkeys(['baseline',chosen])} for split in ['calibration','held_out','all_15']},
 'interpretation':'Conditional MAE may worsen when coverage increases; compare common valid pixels and all-GT invalid-penalized measures. Do not equate invalid removal with accuracy.'}
 savej(OUT/'summary.json',summary);print('STEREO COMPLETE',json.dumps(summary['results'],indent=2),flush=True)
if __name__=='__main__':main()
