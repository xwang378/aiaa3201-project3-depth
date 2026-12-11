from pathlib import Path
import os,sys,time,json,gc
import cv2,numpy as np,torch
R=Path(__file__).resolve().parents[2]; O=R/'part1_baseline/results/video';O.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(R/'third_party/dav2_runtime'),str(R/'third_party/Video-Depth-Anything')]
from depth_anything_v2.dpt import DepthAnythingV2
from video_depth_anything.video_depth import VideoDepthAnything
DATA=Path(os.environ.get('PROJECT3_DATA_DIR','/data/disk1/shared/aiaa3201/project3_depth'))
C=Path(os.environ.get('PROJECT3_CHECKPOINTS_DIR',str(Path(os.environ['PROJECT3_WEIGHTS_DIR']).parent) if 'PROJECT3_WEIGHTS_DIR' in os.environ else '/data/disk1/shared/aiaa3201/checkpoints'))
cap=cv2.VideoCapture(str(DATA/'davis_rollercoaster.mp4'));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
for i in range(100):
 ok,f=cap.read()
 if not ok:break
 h,w=f.shape[:2];s=min(1,640/max(h,w));f=cv2.resize(f,(round(w*s),round(h*s)));frames.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
cap.release();frames=np.stack(frames);assert len(frames)>0; count=len(frames)
cfg=dict(encoder='vits',features=64,out_channels=[48,96,192,384]);stats=json.loads((O/'metadata.json').read_text()).get('runtime',{}) if (O/'metadata.json').exists() else {}
for key,cls,weight in [('framewise',DepthAnythingV2,'depth_anything_v2_small/depth_anything_v2_vits.pth'),('video',VideoDepthAnything,'video_depth_anything_small/video_depth_anything_vits.pth')]:
 out=O/(key+'.npz')
 if out.exists():continue
 model=cls(**cfg);model.load_state_dict(torch.load(C/weight,map_location='cpu'),strict=True);model.cuda().eval()
 torch.cuda.reset_peak_memory_stats()
 with torch.inference_mode():
  if key=='framewise':
   with torch.autocast('cuda',dtype=torch.float16): model.infer_image(cv2.cvtColor(frames[0],cv2.COLOR_RGB2BGR),518)
  torch.cuda.synchronize();t=time.perf_counter()
  if key=='framewise':
   with torch.autocast('cuda',dtype=torch.float16):depths=np.stack([model.infer_image(cv2.cvtColor(f,cv2.COLOR_RGB2BGR),518) for f in frames])
  else:depths,_=model.infer_video_depth(frames,fps,input_size=518,device='cuda',fp32=False)
  torch.cuda.synchronize();elapsed=time.perf_counter()-t
 assert depths.shape==frames.shape[:3] and np.isfinite(depths).all()
 stats[key]={'seconds':elapsed,'seconds_per_frame':elapsed/count,'peak_gpu_allocated_mb':torch.cuda.max_memory_allocated()/2**20}
 np.savez_compressed(out,depths=depths.astype(np.float32));print(key,stats[key],flush=True)
 del model,depths;gc.collect();torch.cuda.empty_cache()
A=np.load(O/'framewise.npz')['depths'];B=np.load(O/'video.npz')['depths'];limits=[(float(x.min()),float(x.max())) for x in [A,B]]
h,w=frames.shape[1:3];writer=cv2.VideoWriter(str(O/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w*3,h+40));assert writer.isOpened()
for i,f in enumerate(frames):
 cols=[cv2.cvtColor(f,cv2.COLOR_RGB2BGR)]
 for x,(lo,hi) in zip([A[i],B[i]],limits):cols.append(cv2.applyColorMap(np.uint8(np.clip((x-lo)/(hi-lo),0,1)*255),cv2.COLORMAP_TURBO))
 canvas=np.zeros((h+40,w*3,3),np.uint8);canvas[40:]=np.hstack(cols)
 for j,label in enumerate(['RGB','DA V2 Small: relative depth','Video DA Small: relative depth']):cv2.putText(canvas,label,(j*w+10,27),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
 writer.write(canvas)
 if i in [0,17,34,51,len(frames)-1]:cv2.imwrite(str(O/f'frame_{i:03d}.jpg'),canvas)
writer.release()
meta={'frames':count,'fps':fps,'output_shape':list(frames.shape),'input_size':518,'max_res':640,'precision':'FP16 autocast','normalization':'per-method global min/max over all available frames; larger relative inverse depth is nearer','limits':limits,'hardware':torch.cuda.get_device_name(0),'torch':torch.__version__,'runtime':stats,'timing':'framewise excludes one warmup; video includes complete offline sequence inference, excludes loading and saving'}
(O/'metadata.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
