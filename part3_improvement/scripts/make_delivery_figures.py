"""Publication-oriented diagrams, labelled stereo cases, application ablation and final clip."""
from pathlib import Path
import os,json,csv
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np,cv2,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import stereo_explore as stereo
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'part3_improvement/results';OUT=R/'delivery_figures_v1';cv2.setNumThreads(4)
def box(ax,x,y,w,h,text,color='#edf3f8',size=10):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.08',linewidth=1,edgecolor='#38556b',facecolor=color);ax.add_patch(p);ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size);return p
def arrow(ax,a,b,color='#38556b'):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,linewidth=1.2,color=color))
def main():
 OUT.mkdir(exist_ok=False,parents=True)
 fig,ax=plt.subplots(figsize=(16,8));ax.set_xlim(0,16);ax.set_ylim(0,8);ax.axis('off')
 ax.text(.25,7.6,'Metric depth: scene-grouped training and frozen RGB-only deployment',fontsize=17,weight='bold')
 box(ax,.4,5.4,1.65,1.1,'RGB\n480 x 640');box(ax,2.55,5.4,2.2,1.1,'Original + flip\nUniDepthV2 ViT-S\nFrozen; batched FP16')
 box(ax,5.25,5.4,2.0,1.1,'Align flipped depth\nGeometric mean\nof base depths')
 box(ax,7.9,6.15,2.2,.8,'Refiner: epoch 12\nRGB + log depth');box(ax,7.9,4.9,2.2,.8,'Refiner: epoch 24\nRGB + log depth')
 box(ax,10.7,5.4,2.15,1.1,'Flip-log-residual fusion\nwithin each member;\ngeometric member mean',size=9)
 box(ax,13.5,5.4,2.05,1.1,'Raw metric depth\nFloat32 meters\nNo test scale fitting')
 for a,b in [((2.05,5.95),(2.55,5.95)),((4.75,5.95),(5.25,5.95)),((7.25,5.95),(7.9,6.55)),((7.25,5.95),(7.9,5.3)),((10.1,6.55),(10.7,6.1)),((10.1,5.3),(10.7,5.8)),((12.85,5.95),(13.5,5.95))]:arrow(ax,a,b)
 box(ax,.4,2.7,2.2,1.05,'795 development images\n249 scene groups\nFixed 5 folds',color='#fff2d0')
 box(ax,3.2,2.7,3.0,1.05,'Fit fold scales + lightweight heads\nSelect fixed ensemble on merged OOF\nRefit on all 795; freeze weights',color='#fff2d0',size=9)
 box(ax,7.0,2.7,2.6,1.05,'12 development RGBs\nSpeed + numerical checks\nFreeze batch execution',color='#fff2d0',size=9)
 arrow(ax,(2.6,3.23),(3.2,3.23));arrow(ax,(6.2,3.23),(7,3.23));arrow(ax,(5.2,3.75),(8.5,4.9));arrow(ax,(8.3,3.75),(9.2,4.9))
 box(ax,10.4,2.7,2.35,1.05,'654 test images + GT\nEvaluation only\nNo fitting or selection',color='#f5e6e6',size=9)
 box(ax,13.3,2.7,2.25,1.05,'Fixed crop and masks\nAbsRel / RMSE / delta1\nEqual image average',color='#f5e6e6',size=9)
 arrow(ax,(14.5,5.4),(14.5,3.75));arrow(ax,(12.75,3.23),(13.3,3.23))
 ax.text(.45,1.65,'Alternative deployment presets: global scalar (lowest cost)  |  single-base refiner  |  fused ensemble (highest measured accuracy)',fontsize=11)
 ax.text(.45,.9,'Additional controlled branches: fixed-coverage stereo / WLS coverage trade-off; confidence-gated video flow fusion; background-only blur.',fontsize=10)
 ax.text(.45,.4,'Earlier project test versions were inspected. This version uses development-only fitting/selection and a version-specific freeze.',fontsize=9,color='#6b4d4d')
 fig.savefig(OUT/'pipeline.png',dpi=170,bbox_inches='tight');fig.savefig(OUT/'pipeline.svg',bbox_inches='tight');plt.close(fig)
 # Labelled stereo cases: fixed challenging scenes; same disparity/error color scales within each figure.
 exp=R/'stereo_multidirectional_v1' if (R/'stereo_multidirectional_v1/summary.json').exists() else R/'stereo_fixed_coverage_v1'
 summary=json.loads((exp/'summary.json').read_text());choice=summary['selected']
 with (exp/'final_per_scene.csv').open() as f:rows=list(csv.DictReader(f))
 for s in ['PianoL','Jadeplant','ArtL']:
  l,r,c,g=stereo.load(s);base=np.load(ROOT/f'part1_baseline/results/stereo/{s}/prediction.npz')['disparity'];new=np.load(exp/s/'prediction.npz')['disparity'];v=stereo.valid(base,c);nv=stereo.valid(new,c);gv=np.isfinite(g)&(g>0)
  assert np.array_equal(v,nv)
  e0=np.abs(base-g);e1=np.abs(new-g);fig,axes=plt.subplots(2,4,figsize=(16,7.4),layout='constrained')
  images=[cv2.cvtColor(l,cv2.COLOR_BGR2RGB),np.ma.masked_where(~gv,g),np.ma.masked_where(~v,base),np.ma.masked_where(~nv,new),~v,np.ma.masked_where(~(gv&v),e0),np.ma.masked_where(~(gv&nv),e1),np.ma.masked_where(~(gv&v),e0-e1)]
  titles=['Left RGB','GT disparity (px)','Original disparity (px)',choice+' (px)','Original invalid mask (white)','Original error (px)','Improved error (px)','Error reduction (px)']
  for j,(a,x,title) in enumerate(zip(axes.flat,images,titles)):
   if j==0:a.imshow(x)
   elif j==4:a.imshow(x,cmap='gray',vmin=0,vmax=1)
   else:
    im=a.imshow(x,cmap='RdBu' if j==7 else 'magma' if j in [5,6] else 'turbo',vmin=-2 if j==7 else 0,vmax=2 if j==7 else 10 if j in [5,6] else c['ndisp']);fig.colorbar(im,ax=a,shrink=.7)
   a.set_title(title,fontsize=9);a.axis('off')
  old=next(r for r in rows if r['scene']==s and r['method']=='baseline');rr=next(r for r in rows if r['scene']==s and r['method']==choice)
  fig.suptitle(f"{s}: MAE {float(old['mae_px']):.3f} -> {float(rr['mae_px']):.3f}px; identical valid pixels, coverage {100*float(rr['valid_fraction']):.1f}%",fontsize=12)
  fig.savefig(OUT/f'stereo_{s}.png',dpi=150);plt.close(fig)
 # Fixed959 application: rendering ablation separated from depth correction.
 app=R/'scene_cv_5fold/fused_refiner_v2/evidence_v1/application'
 names=['rgb','baseline_legacy','refined_legacy','refined_background_only','gt_background_only_reference']
 labels=['RGB','Raw depth + standard blur','Final depth + standard blur','Final depth + background blur','GT-derived reference']
 imgs=[cv2.cvtColor(cv2.imread(str(app/(n+'.png'))),cv2.COLOR_BGR2RGB) for n in names]
 fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
 for a,img,label in zip(axes.flat,imgs,labels):a.imshow(img);a.set_title(label,fontsize=11);a.axis('off')
 a=axes.flat[-1];err=np.mean(np.abs(imgs[3].astype(np.float32)-imgs[4]),axis=-1)/255;im=a.imshow(err,cmap='magma',vmin=0,vmax=.1);a.set_title('Final image-space residual (0-1)');a.axis('off');fig.colorbar(im,ax=a,shrink=.7)
 fig.suptitle('NYU959: same focus2m / transition1m / sigma12px; synthetic GT reference is not a perceptual score',fontsize=12)
 fig.savefig(OUT/'application_ablation.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,5,figsize=(15,3.8),layout='constrained')
 for a,img,label in zip(axes,imgs,labels):a.imshow(img[140:350,420:630]);a.set_title(label,fontsize=9);a.axis('off')
 fig.suptitle('Fixed lamp crop: distinguish foreground color bleeding from depth-mask error',fontsize=12);fig.savefig(OUT/'application_lamp_crop.png',dpi=160);plt.close(fig)
 # Compact required clip with fixed normalization and one RGB panel.
 source='/data/disk1/shared/aiaa3201/project3_depth/davis_rollercoaster.mp4';cap=cv2.VideoCapture(source);fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
 while len(frames)<100:
  ok,f=cap.read()
  if not ok:break
  h,w=f.shape[:2];sc=min(1,640/max(h,w));frames.append(cv2.resize(f,(round(w*sc),round(h*sc))))
 cap.release();n=len(frames);h,w=frames[0].shape[:2]
 inp=R/'video_current_environment_v1' if (R/'video_current_environment_v1/summary.json').exists() else ROOT/'part1_baseline/results/video';a=np.load(inp/'framewise.npz')['depths'];b=np.load(inp/'video.npz')['depths'];flowdir=R/'video_flow_current_environment_v1' if (R/'video_flow_current_environment_v1/summary.json').exists() else R/'video_flow_v2_halfres';improved=np.load(flowdir/'video_refined.npz')['depths'];assert len(a)==len(b)==len(improved)==n==70
 lo0,hi0=float(a.min()),float(a.max());lo1,hi1=float(b.min()),float(b.max())
 def color(d,lo,hi):return cv2.applyColorMap(np.uint8(np.clip((d-lo)/(hi-lo),0,1)*255),cv2.COLORMAP_TURBO)
 writer=cv2.VideoWriter(str(OUT/'rgb_framewise_video_improved.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(4*w,h+40));assert writer.isOpened()
 for i,f in enumerate(frames):
  canvas=np.zeros((h+40,4*w,3),np.uint8);canvas[40:]=np.hstack([f,color(a[i],lo0,hi0),color(b[i],lo1,hi1),color(improved[i],lo1,hi1)])
  for j,label in enumerate(['RGB','DA V2 Small: relative depth','VDA Small: relative depth','VDA + half-res flow: relative depth']):cv2.putText(canvas,label,(j*w+8,26),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
  writer.write(canvas)
  if i in [0,17,34,51,69]:cv2.imwrite(str(OUT/f'video_frame_{i:03d}.jpg'),canvas)
 writer.release();cap=cv2.VideoCapture(str(OUT/'rgb_framewise_video_improved.mp4'));count=0
 while True:
  ok,_=cap.read()
  if not ok:break
  count+=1
 cap.release();assert count==n
 (OUT/'manifest.json').write_text(json.dumps({'stereo_experiment':str(exp.relative_to(ROOT)),'stereo_selected':choice,'stereo_cases':['PianoL','Jadeplant','ArtL'],'application_nyu_index_0based':959,'application_crop_xywh':[420,140,210,210],'video_frames':count,'fps':fps,'video_base_cache':str(inp.relative_to(ROOT)),'video_improvement_cache':str(flowdir.relative_to(ROOT)),'video_improvement':'Farneback half-resolution conservative operating point; other flow alternatives kept separately','normalization':'VDA improvement shares original VDA whole-clip min/max; DA V2 uses its own original fixed range; no metric-scale correspondence between methods'},indent=2))
 print('DELIVERY_FIGURES_COMPLETE',OUT,flush=True)
if __name__=='__main__':main()
