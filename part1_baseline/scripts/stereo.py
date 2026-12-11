from pathlib import Path
import os, cv2, numpy as np, json, re, csv, time
ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('PROJECT3_DATA_DIR','/data/disk1/shared/aiaa3201/project3_depth'))/'MiddEval3/trainingQ'
OUT=ROOT/'results/stereo'; OUT.mkdir(parents=True,exist_ok=True)
def pfm(p):
 with open(p,'rb') as f:
  assert f.readline().strip()==b'Pf'
  w,h=map(int,f.readline().split()); scale=float(f.readline())
  return np.flipud(np.fromfile(f,dtype='<f4' if scale<0 else '>f4').reshape(h,w))
def color(a,mask):
 lo,hi=np.percentile(a[mask],[2,98]); v=np.uint8(np.clip((a-lo)/max(hi-lo,1e-6),0,1)*255)
 v=cv2.applyColorMap(v,cv2.COLORMAP_TURBO); v[~mask]=0;return v
rows=[]
for p in sorted(DATA.iterdir()):
 if not p.is_dir():continue
 out=OUT/p.name;out.mkdir(exist_ok=True)
 l=cv2.imread(str(p/'im0.png'));r=cv2.imread(str(p/'im1.png'))
 txt=(p/'calib.txt').read_text()
 def value(k):return float(re.search(r'^'+k+r'=(.*)$',txt,re.M)[1])
 focal=float(re.search(r'cam0=\[([\d.]+)',txt)[1]); nd=int(np.ceil(value('ndisp')/16)*16)
 model=cv2.StereoSGBM_create(minDisparity=0,numDisparities=nd,blockSize=5,P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
 t=time.perf_counter();d=model.compute(cv2.cvtColor(l,cv2.COLOR_BGR2GRAY),cv2.cvtColor(r,cv2.COLOR_BGR2GRAY)).astype(np.float32)/16; elapsed=time.perf_counter()-t
 valid=np.isfinite(d)&(d>0)&((d+value('doffs'))>0)
 z=np.full(d.shape,np.nan,np.float32);z[valid]=focal*value('baseline')/(d[valid]+value('doffs'))/1000
 gt=pfm(p/'disp0GT.pfm');mask=np.isfinite(gt)&(gt>0); both=mask&valid
 row=dict(scene=p.name,mae_px=float(np.abs(d[both]-gt[both]).mean()),valid_fraction=float(both.sum()/mask.sum()),seconds=elapsed,gt_pixels=int(mask.sum()),valid_pixels=int(both.sum()),absolute_error_sum=float(np.abs(d[both]-gt[both]).sum()))
 rows.append(row);np.savez_compressed(out/'prediction.npz',disparity=d,depth_m=z,valid=valid)
 cv2.imwrite(str(out/'comparison.jpg'),np.hstack([l,r,color(d,valid),color(z,valid)]));cv2.imwrite(str(out/'invalid.png'),np.uint8(~valid)*255)
 print(json.dumps(row),flush=True)
with open(OUT/'metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary={'scenes':len(rows),'mean_scene_mae_px':float(np.mean([r['mae_px'] for r in rows])),'mean_scene_valid_fraction':float(np.mean([r['valid_fraction'] for r in rows])),'pooled_mae_px':sum(r['absolute_error_sum'] for r in rows)/sum(r['valid_pixels'] for r in rows),'pooled_valid_fraction':sum(r['valid_pixels'] for r in rows)/sum(r['gt_pixels'] for r in rows),'invalid_rule':'disparity <= 0 or nonfinite or disparity + doffs <= 0; MAE evaluated only where GT and prediction valid','parameters':{'blockSize':5,'uniquenessRatio':10,'speckleWindowSize':100,'speckleRange':2,'numDisparities':'ceil(calib.ndisp/16)*16'}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
