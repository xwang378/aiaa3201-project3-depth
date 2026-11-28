"""Final frozen NYU figures and fixed-parameter application evaluation. No selection/fitting."""
from pathlib import Path
import os,json,csv,time,hashlib
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np,cv2,h5py
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[2];EXP=ROOT/'part3_improvement/results/scene_cv_5fold/fused_refiner_v2'
OUT=EXP/'evidence_v1';FOCUS=2.;TRANSITION=1.;SIGMA=12.;APP_INDEX=959
cv2.setNumThreads(4)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def savej(p,x):p.write_text(json.dumps(x,indent=2))
def mask(g):
 m=np.zeros(g.shape,bool);m[45:471,41:601]=True;return m&np.isfinite(g)&(g>.001)&(g<10)
def alpha(d,focus=FOCUS):return np.clip((d-focus)/TRANSITION,0,1).astype(np.float32)
def blur(rgb,a,aware):
 if aware:
  den=cv2.GaussianBlur(a,(0,0),SIGMA)
  bg=cv2.GaussianBlur(rgb.astype(np.float32)*a[...,None],(0,0),SIGMA)/np.maximum(den[...,None],1e-5)
 else:bg=cv2.GaussianBlur(rgb.astype(np.float32),(0,0),SIGMA)
 return np.rint(np.clip((1-a[...,None])*rgb+a[...,None]*bg,0,255)).astype(np.uint8)
def main():
 OUT.mkdir(parents=True,exist_ok=False);figdir=OUT/'visuals';appdir=OUT/'application';figdir.mkdir();appdir.mkdir()
 test=json.loads((EXP/'test/test_summary.json').read_text())
 assert test['images']==654 and test['baseline_verified'] and test['scalar_baseline_verified']
 assert digest(EXP/'test/predictions.h5')==test['refined_predictions_sha256']
 with (EXP/'test/test_per_image.csv').open() as f:rows=list(csv.DictReader(f))
 assert len(rows)==654 and sorted(int(r['test_position']) for r in rows)==list(range(654))
 for name in ['baseline','scalar','previous_refiner','refined']:
  for k in ['absrel','rmse_m','delta1']:assert np.isclose(np.mean([float(r[f'{name}_{k}']) for r in rows]),test[name][k],atol=1e-12,rtol=1e-10)
 order=sorted(rows,key=lambda r:float(r['refined_absrel']))
 cases=[('median_final',order[len(order)//2]),('largest_improvement',max(rows,key=lambda r:float(r['absrel_improvement_vs_raw'])))]
 cases += [(f'hardest_{i+1}',r) for i,r in enumerate(order[-3:][::-1])]
 cases += [(f'largest_worsening_{i+1}',r) for i,r in enumerate(sorted(rows,key=lambda r:float(r['absrel_improvement_vs_raw']))[:3])]
 unique={}
 for tag,r in cases:unique.setdefault(int(r['test_position']),{'row':r,'tags':[]})['tags'].append(tag)
 with h5py.File('/data/disk1/shared/aiaa3201/project3_depth/nyu_depth_v2_labeled.mat','r') as src, h5py.File(ROOT/'part2_reproduction/results/nyu/predictions.h5','r') as base, h5py.File(ROOT/'part3_improvement/results/scene_cv_5fold/residual_refiner_v1/test/predictions.h5','r') as prev,h5py.File(EXP/'test/predictions.h5','r') as final:
  ids=final['nyu_index_0based'][:];assert np.array_equal(ids,base['nyu_index_0based'][:]) and np.array_equal(ids,prev['nyu_index_0based'][:])
  assert bool(final.attrs['complete']) and final['done'][:].all()
  for pos,item in unique.items():
   i=int(ids[pos]);rgb=src['images'][i].transpose(2,1,0);g=src['depths'][i].T;v=np.isfinite(g)&(g>.001)&(g<10)
   d0=base['depth_m'][pos];d1=prev['depth_m'][pos];d2=final['depth_m'][pos];ds=d0*.9435679974243143
   e0=np.abs(np.clip(d0,.001,10)-g);e2=np.abs(np.clip(d2,.001,10)-g)
   fig,ax=plt.subplots(3,3,figsize=(15,11.6),layout='constrained')
   ims=[rgb,np.ma.masked_where(~v,g),d0,ds,d1,d2,np.ma.masked_where(~v,e0),np.ma.masked_where(~v,e2),np.ma.masked_where(~v,e0-e2)]
   titles=['RGB','Ground truth (m)','Raw UniDepthV2 (m)','Global scale (m)','Previous refiner (m)','Frozen fused ensemble (m)','Raw absolute error (m)','Final absolute error (m)','Error reduction: raw - final (m)']
   for j,(a,x,title) in enumerate(zip(ax.flat,ims,titles)):
    if j==0:a.imshow(x)
    else:
     im=a.imshow(x,cmap='RdBu' if j==8 else 'magma' if j>=6 else 'turbo',vmin=-.5 if j==8 else 0,vmax=.5 if j==8 else 2 if j>=6 else 10);fig.colorbar(im,ax=a,shrink=.7)
    a.add_patch(Rectangle((41,45),560,426,fill=False,edgecolor='white',linewidth=.6));a.set_title(title,fontsize=10);a.axis('off')
   r=item['row'];fig.suptitle(f"NYU {i} (0-based) | {', '.join(item['tags'])}\nAbsRel {float(r['baseline_absrel']):.4f} -> {float(r['refined_absrel']):.4f}; white rectangle: evaluation crop",fontsize=12)
   fig.savefig(figdir/f'case_nyu_{i}.png',dpi=130);plt.close(fig)
   # Highest final-error patch, selected for failure diagnosis, not for tuning.
   score=cv2.boxFilter((e2*mask(g)).astype(np.float32),-1,(100,100),normalize=True);score[:95]=-1;score[421:]=-1;score[:,:91]=-1;score[:,551:]=-1
   y,x=np.unravel_index(np.argmax(score),score.shape);ys=slice(y-50,y+50);xs=slice(x-50,x+50)
   fig,axes=plt.subplots(1,4,figsize=(11,3),layout='constrained')
   for j,(a,img,name) in enumerate(zip(axes,[rgb[ys,xs],g[ys,xs],d0[ys,xs],d2[ys,xs]],['RGB','GT','Raw','Final'])):
    a.imshow(img,**({} if j==0 else {'cmap':'turbo','vmin':0,'vmax':10}));a.set_title(name);a.axis('off')
   fig.savefig(figdir/f'zoom_nyu_{i}.png',dpi=150);plt.close(fig);item['zoom_xywh']=[int(x-50),int(y-50),100,100]
   print('FIGURE',i,item['tags'],flush=True)
  # Fixed depth application on every test image: post-test analysis, not model selection.
  sums={k:[] for k in ['baseline','scalar','previous_refiner','refined']};render={k:{'legacy':[],'background_only':[]} for k in sums};saved={};app_rows=[];timings=[]
  for pos,i in enumerate(ids):
   i=int(i);g=src['depths'][i].T;v=mask(g);rgb=src['images'][i].transpose(2,1,0).copy();raw=base['depth_m'][pos]
   depths={'baseline':raw,'scalar':raw*.9435679974243143,'previous_refiner':prev['depth_m'][pos],'refined':final['depth_m'][pos]}
   ag=alpha(g);target=blur(rgb,ag,True)
   for k,d in depths.items():
    a=alpha(d);ae=float(np.abs(a-ag)[v].mean());sums[k].append(ae)
    t=time.perf_counter();old=blur(rgb,a,False);new=blur(rgb,a,True);elapsed=(time.perf_counter()-t)*1000
    if k=='refined':timings.append(elapsed)
    for mode,img in [('legacy',old),('background_only',new)]:render[k][mode].append(float(np.abs(img.astype(np.float32)-target.astype(np.float32))[v].mean()/255))
    app_rows.append({'test_position':pos,'nyu_index_0based':i,'method':k,'alpha_mae':ae,'legacy_render_mae_0_1':render[k]['legacy'][-1],'background_only_render_mae_0_1':render[k]['background_only'][-1]})
    if i==APP_INDEX:
     cv2.imwrite(str(appdir/f'{k}_legacy.png'),cv2.cvtColor(old,cv2.COLOR_RGB2BGR));cv2.imwrite(str(appdir/f'{k}_background_only.png'),cv2.cvtColor(new,cv2.COLOR_RGB2BGR));saved[k]={'alpha_mae':ae,'legacy_render_mae_0_1':render[k]['legacy'][-1],'background_only_render_mae_0_1':render[k]['background_only'][-1]}
   if i==APP_INDEX:
    saved_rgb=rgb;saved_depths=depths;saved_gt=g
    cv2.imwrite(str(appdir/'rgb.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));cv2.imwrite(str(appdir/'gt_background_only_reference.png'),cv2.cvtColor(target,cv2.COLOR_RGB2BGR))
   if (pos+1)%100==0:print('APPLICATION',pos+1,'/654',flush=True)
  assert saved
  summary={'fixed_image_nyu_index_0based':APP_INDEX,'focus_m':FOCUS,'transition_m':TRANSITION,'blur_sigma_px':SIGMA,
   'all_654_images_equal_weight':{k:{'alpha_mae':float(np.mean(sums[k])),'legacy_render_mae_0_1':float(np.mean(render[k]['legacy'])),'background_only_render_mae_0_1':float(np.mean(render[k]['background_only']))} for k in sums},
   'fixed_image':saved,'renderer':'Gaussian RGB*alpha / Gaussian alpha, then blend with original using alpha. Prevents foreground color from contributing to the background blur kernel.',
   'render_reference':'GT-derived alpha and background-only renderer; same fixed optical effect. Rendering error is a synthetic-reference proxy, not a human perceptual score.',
   'alpha_definition':'clip((depth-2m)/1m,0,1); MAE vs GT-derived alpha on course-valid crop pixels',
   'timing':'Timing vector measures BOTH renderer variants on final depth, CPU4threads; not single-render latency','both_renderers_mean_ms':float(np.mean(timings)),
   'no_fitting_or_setting_selection':True,'caveat':'Post-test application analysis using previously inspected benchmark. Fixed959 illustration retained across versions, no best-case replacement.'}
  savej(appdir/'summary.json',summary)
  with (appdir/'per_image.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(app_rows[0]));w.writeheader();w.writerows(app_rows)
  # Same focus trajectory for all methods and the GT illustration, no per-method tuning.
  writer=cv2.VideoWriter(str(appdir/'focus_demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(640*3,480*2+64));assert writer.isOpened()
  for frame in range(120):
   focus=2.+.75*np.sin(2*np.pi*frame/120);panels=[saved_rgb]+[blur(saved_rgb,alpha(saved_depths[k],focus),True) for k in ['baseline','scalar','previous_refiner','refined']]+[blur(saved_rgb,alpha(saved_gt,focus),True)]
   canvas=np.zeros((1024,1920,3),np.uint8)
   for j,(img,label) in enumerate(zip(panels,['RGB','Raw depth app','Global scale app','Previous refiner app','Final ensemble app','GT reference app'])):
    row,col=divmod(j,3);y=row*512;canvas[y+32:y+512,col*640:(col+1)*640]=cv2.cvtColor(img,cv2.COLOR_RGB2BGR);cv2.putText(canvas,f'{label} | focus {focus:.2f}m',(col*640+8,y+23),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
   writer.write(canvas)
  writer.release();cap=cv2.VideoCapture(str(appdir/'focus_demo.mp4'));n=0
  while True:
   ok,_=cap.read()
   if not ok:break
   n+=1
  cap.release();assert n==120
  savej(OUT/'case_manifest.json',{'cases':list(unique.values()),'selection':'Post-test largest improvements/worsenings, highest final errors and median; not used for fitting','code_sha256':digest(__file__),'verified_demo_frames':n,'test_summary_sha256':digest(EXP/'test/test_summary.json')})
  fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained');names=['Raw','Scale','Refiner v1','Fused v2']
  for ax,key,title in zip(axes,['absrel','rmse_m','delta1'],['AbsRel (lower better)','RMSE m (lower better)','delta1 (higher better)']):
   vals=[test[k][key] for k in ['baseline','scalar','previous_refiner','refined']];ax.bar(names,vals,color=['#8c8c8c','#67a9cf','#2166ac','#1b7837']);ax.set_title(title);ax.tick_params(axis='x',rotation=20)
   for j,v in enumerate(vals):ax.text(j,v,f'{v:.4f}',ha='center',va='bottom',fontsize=8)
   ax.set_ylim(0,max(vals)*1.18)
  fig.savefig(figdir/'ablation_test.png',dpi=180);plt.close(fig)
 print('FINAL EVIDENCE COMPLETE',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
