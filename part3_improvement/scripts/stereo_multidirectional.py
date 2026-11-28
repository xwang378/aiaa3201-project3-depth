"""Bounded multi-directional SGM follow-up; calibration selection, identical baseline validity."""
from pathlib import Path
import json,csv,time
import stereo_explore as c
from stereo_fixed_coverage import refine
import cv2,numpy as np
ROOT=c.ROOT;OUT=ROOT/'part3_improvement/results/stereo_multidirectional_v1'
SPECS={'hh_gray3':(False,3,cv2.STEREO_SGBM_MODE_HH,32),'hh_gray5':(False,5,cv2.STEREO_SGBM_MODE_HH,32),'hh_color3':(True,3,cv2.STEREO_SGBM_MODE_HH,32),'hh4_gray3':(False,3,cv2.STEREO_SGBM_MODE_HH4,32),'hh_gray3_smooth':(False,3,cv2.STEREO_SGBM_MODE_HH,64)}
CANDIDATES={'incumbent':None}
for name in SPECS:CANDIDATES[name+'_median']=(name,1.)
CANDIDATES['hh_gray3_half_median']=('hh_gray3',.5)

def predict(l,r,cal,opts):
 color,b,mode,p2=opts;channels=3 if color else 1
 a,z=(l,r) if color else (cv2.cvtColor(l,cv2.COLOR_BGR2GRAY),cv2.cvtColor(r,cv2.COLOR_BGR2GRAY))
 m=cv2.StereoSGBM_create(minDisparity=0,numDisparities=int(np.ceil(cal['ndisp']/16)*16),blockSize=b,P1=8*channels*b*b,P2=p2*channels*b*b,disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=mode)
 return m.compute(a,z).astype(np.float32)/16

def main():
 OUT.mkdir(parents=True,exist_ok=False)
 prior=ROOT/'part3_improvement/results/stereo_fixed_coverage_v1';old=json.loads((prior/'summary.json').read_text());split=old['protocol']['split'];cal=split['calibration'];held=split['held_out']
 protocol={'split':split,'specs':SPECS,'candidates':CANDIDATES,'selection':'Calibration mean-scene conditional MAE only; ties prefer incumbent. All outputs retain baseline validity exactly.',
 'fallback':'Use prior fixed-coverage result where a new matcher is invalid. Median only at original-valid locations.',
 'history':'WLS and first fixed-coverage held-out scores were inspected during earlier exploration. New candidate choice uses only ten calibration scenes; this is a later protocol revision, not a pristine unseen benchmark.',
 'source_code_sha256':c.sha(__file__),'incumbent_summary_sha256':c.sha(prior/'summary.json'),'opencv':cv2.__version__,'source':'https://docs.opencv.org/4.10.0/d2/d85/classcv_1_1StereoSGBM.html'}
 c.savej(OUT/'protocol.json',protocol);cache={};rows=[]
 def load(s,all_alt=True):
  l,r,ca,g=c.load(s);base=np.load(ROOT/f'part1_baseline/results/stereo/{s}/prediction.npz')['disparity'];inc=np.load(prior/s/'prediction.npz')['disparity']
  assert np.array_equal(c.valid(base,ca),c.valid(inc,ca))
  return l,r,ca,g,base,inc,{k:predict(l,r,ca,v) for k,v in SPECS.items()} if all_alt else {}
 def compose(base,inc,alt,ca,amount):
  v=c.valid(base,ca);ok=v&c.valid(alt,ca);d=inc.copy();d[ok]=(1-amount)*inc[ok]+amount*alt[ok]
  med=cv2.medianBlur(d,3);good=v&c.valid(med,ca);d[good]=med[good];assert np.array_equal(v,c.valid(d,ca));return d
 for s in cal:
  l,r,ca,g,base,inc,alts=load(s);cache[s]=(l,r,ca,g,base,inc,alts)
  for name,opts in CANDIDATES.items():
   d=inc if opts is None else compose(base,inc,alts[opts[0]],ca,opts[1]);row=c.metrics(s,name,d,g,ca,base)|{'seconds':0.,'split':'calibration'};rows.append(row)
   print('CAL',s,name,round(row['mae_px'],6),flush=True)
 scores={k:c.aggregate([r for r in rows if r['method']==k]) for k in CANDIDATES};selected=min(scores,key=lambda k:(scores[k]['mae_px'],k!='incumbent',k))
 c.savej(OUT/'frozen.json',{'selected':selected,'calibration_scores':scores,'protocol_sha256':c.sha(OUT/'protocol.json'),'held_out_used_for_selection':False});print('MULTIDIRECTIONAL_FROZEN',selected,flush=True)
 finalrows=[]
 for s in sorted(cal+held):
  l,r,ca,g,base,inc,alts=cache.get(s) or load(s,False)
  for name in dict.fromkeys(['baseline','incumbent',selected]):
   times=[]
   for _ in range(3):
    t=time.perf_counter();fresh=c.predict(l,r,ca,c.CANDIDATES['baseline'])
    if name=='baseline':d=fresh
    else:
     small=c.predict(l,r,ca,c.CANDIDATES['gray3']);d=refine(fresh,small,ca,1.,True)
     if name!='incumbent':
      opts=CANDIDATES[name];alt=predict(l,r,ca,SPECS[opts[0]]);d=compose(fresh,d,alt,ca,opts[1])
    times.append(time.perf_counter()-t)
   if name=='baseline':d=base
   elif name=='incumbent':d=inc
   else:
    opts=CANDIDATES[name];alt=alts.get(opts[0]);alt=predict(l,r,ca,SPECS[opts[0]]) if alt is None else alt;d=compose(base,inc,alt,ca,opts[1])
   row=c.metrics(s,name,d,g,ca,base)|{'seconds':float(np.median(times)),'split':'calibration' if s in cal else 'held_out'};finalrows.append(row)
   if name==selected:
    dest=OUT/s;dest.mkdir();v=c.valid(d,ca);z=np.full(d.shape,np.nan,np.float32);z[v]=ca['focal']*ca['baseline']/(d[v]+ca['doffs'])/1000
    np.savez_compressed(dest/'prediction.npz',disparity=d,depth_m=z,valid=v)
    cv2.imwrite(str(dest/'comparison.jpg'),np.hstack([l,c.color(base,v,ca['ndisp']),c.color(d,v,ca['ndisp']),c.color(np.abs(base-g),v&np.isfinite(g)&(g>0),10),c.color(np.abs(d-g),v&np.isfinite(g)&(g>0),10)]))
  print('MULTIDIRECTIONAL_SCENE',s,flush=True)
 for fname,items in [('calibration_candidates.csv',rows),('final_per_scene.csv',finalrows)]:
  with (OUT/fname).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
 results={s:{k:c.aggregate([r for r in finalrows if r['method']==k and (s=='all_15' or r['split']==s)]) for k in dict.fromkeys(['baseline','incumbent',selected])} for s in ['calibration','held_out','all_15']}
 c.savej(OUT/'summary.json',{'selected':selected,'results':results,'protocol':protocol,'timing':'Four CPU threads; median of three complete runs incl baseline + incumbent + additional matcher, if used; excludes I/O. CPU memory not measured.'});print('MULTIDIRECTIONAL_COMPLETE',json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
