"""Calibration-only selection of a stereo refinement that preserves original validity exactly.
Protocol revision after the WLS coverage experiment; earlier held-out WLS scores were inspected.
"""
from pathlib import Path
import json,time,csv,hashlib
import stereo_explore as common
import cv2,numpy as np
ROOT=common.ROOT;OUT=ROOT/'part3_improvement/results/stereo_fixed_coverage_v1'
CANDIDATES={'baseline':('baseline',0.,False),'median3':('baseline',0.,True),'gray3_full':('gray3',1.,False),'gray3_half':('gray3',.5,False),'gray3_full_median':('gray3',1.,True),'color3_full':('color3',1.,False),'color3_half':('color3',.5,False)}
def refine(base,alt,c,amount,median):
 v=common.valid(base,c);ok=v&common.valid(alt,c)
 d=base.copy();d[ok]=(1-amount)*base[ok]+amount*alt[ok]
 if median:
  m=cv2.medianBlur(d,3);good=v&common.valid(m,c);d[good]=m[good]
 assert np.array_equal(v,common.valid(d,c));return d

def main():
 OUT.mkdir(parents=True,exist_ok=False)
 old=ROOT/'part3_improvement/results/stereo_explore_v1/protocol.json';split=json.loads(old.read_text())['split'];cal=split['calibration'];held=split['held_out']
 protocol={'split':split,'candidates':CANDIDATES,'selection':'Calibration mean-scene MAE; all candidates preserve original baseline validity per pixel exactly. Ties baseline then name.',
 'validity':'Original cached baseline mask is retained exactly; retain original disparity if alternative matcher invalid. No GT determines mask or pixel decision.',
 'history':'WLS experiment and its five held-out scene scores were inspected before this separate fixed-coverage protocol revision; candidate selection here uses only the same ten calibration scenes.',
 'code_sha256':common.sha(__file__),'shared_code_sha256':common.sha(Path(common.__file__)),'opencv':cv2.__version__}
 common.savej(OUT/'protocol.json',protocol);cache={};rows=[]
 def inputs(s):
  l,r,c,g=common.load(s);base=np.load(ROOT/f'part1_baseline/results/stereo/{s}/prediction.npz')['disparity'];alts={}
  for method in ['gray3','color3']:alts[method]=common.predict(l,r,c,common.CANDIDATES[method])
  alts['baseline']=base;return l,r,c,g,base,alts
 for s in cal:
  l,r,c,g,base,alts=inputs(s);cache[s]=(l,r,c,g,base,alts)
  for name,(source,a,median) in CANDIDATES.items():
   d=refine(base,alts[source],c,a,median);row=common.metrics(s,name,d,g,c,base)|{'seconds':0.,'split':'calibration'};rows.append(row)
 scores={k:common.aggregate([r for r in rows if r['method']==k]) for k in CANDIDATES}
 selected=min(scores,key=lambda k:(scores[k]['mae_px'],k!='baseline',k))
 common.savej(OUT/'frozen.json',{'selected':selected,'calibration_scores':scores,'protocol_sha256':common.sha(OUT/'protocol.json'),'held_out_used_for_selection':False});print('FIXED_COVERAGE_FROZEN',selected,flush=True)
 finalrows=[]
 for s in sorted(cal+held):
  l,r,c,g,base,alts=cache.get(s) or inputs(s)
  for name in dict.fromkeys(['baseline',selected]):
   source,a,median=CANDIDATES[name];spec=common.CANDIDATES[source];times=[]
   for _ in range(3):
    t=time.perf_counter();fresh=common.predict(l,r,c,common.CANDIDATES['baseline'])
    alt=fresh if source=='baseline' else common.predict(l,r,c,spec)
    d=refine(fresh,alt,c,a,median);times.append(time.perf_counter()-t)
   # Use cached exact baseline for output/control so identical validity is guaranteed.
   d=refine(base,alts[source],c,a,median)
   row=common.metrics(s,name,d,g,c,base)|{'seconds':float(np.median(times)),'split':'calibration' if s in cal else 'held_out'};finalrows.append(row)
   if name==selected:
    dest=OUT/s;dest.mkdir();v=common.valid(d,c);z=np.full(d.shape,np.nan,np.float32);z[v]=c['focal']*c['baseline']/(d[v]+c['doffs'])/1000
    np.savez_compressed(dest/'prediction.npz',disparity=d,depth_m=z,valid=v)
    cv2.imwrite(str(dest/'comparison.jpg'),np.hstack([l,common.color(base,v,c['ndisp']),common.color(d,v,c['ndisp']),common.color(np.abs(base-g),v&np.isfinite(g)&(g>0),10),common.color(np.abs(d-g),v&np.isfinite(g)&(g>0),10)]))
 for filename,items in [('calibration_candidates.csv',rows),('final_per_scene.csv',finalrows)]:
  with (OUT/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
 results={s:{k:common.aggregate([r for r in finalrows if r['method']==k and (s=='all_15' or r['split']==s)]) for k in dict.fromkeys(['baseline',selected])} for s in ['calibration','held_out','all_15']}
 common.savej(OUT/'summary.json',{'selected':selected,'results':results,'protocol':protocol,'timing':'Complete CPU pipeline with baseline plus alternative matcher if used, then blending/median; median of three, four CPU threads; excludes I/O. Output uses preserved teammate baseline cache; timing reruns baseline and records this distinction.'})
 print('FIXED_COVERAGE_COMPLETE',json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
