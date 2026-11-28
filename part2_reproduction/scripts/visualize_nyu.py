from pathlib import Path
import csv,json,h5py,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=R/'part2_reproduction/results/nyu';V=O/'examples';V.mkdir(exist_ok=True)
rows=list(csv.DictReader((O/'per_image_metrics.csv').open()));order=sorted(range(len(rows)),key=lambda i:float(rows[i]['absrel']))
chosen=[('best',order[0]),('median',order[len(order)//2])]+[(f'high_error_{j+1}',i) for j,i in enumerate(order[-3:][::-1])]
with h5py.File('/data/disk1/shared/aiaa3201/project3_depth/nyu_depth_v2_labeled.mat') as data,h5py.File(O/'predictions.h5') as pred:
 for tag,j in chosen:
  i=int(rows[j]['nyu_index_0based']);rgb=data['images'][i].transpose(2,1,0);gt=data['depths'][i].T;p=pred['depth_m'][j];err=np.abs(np.clip(p,.001,10)-gt)
  fig,axes=plt.subplots(1,4,figsize=(16,4.3),layout='constrained')
  for ax,img,title in zip(axes,[rgb,gt,p,err],['RGB','Ground truth (m)','UniDepthV2 (m)','Absolute error (m)']):
   if title=='RGB':ax.imshow(img)
   else:
    im=ax.imshow(img,cmap='magma' if title.startswith('Absolute') else 'turbo',vmin=0,vmax=2 if title.startswith('Absolute') else 10);fig.colorbar(im,ax=ax,shrink=.65)
   ax.set_title(title);ax.axis('off')
  fig.suptitle(f'{tag} | NYU index (0-based) {i} | AbsRel={float(rows[j]["absrel"]):.4f} | RMSE={float(rows[j]["rmse_m"]):.3f} m')
  fig.savefig(V/f'{tag}.jpg',dpi=120);plt.close(fig)
(V/'selection.json').write_text(json.dumps([{'tag':tag,**rows[j]} for tag,j in chosen],indent=2))
print('Saved',len(chosen),'labeled examples')
