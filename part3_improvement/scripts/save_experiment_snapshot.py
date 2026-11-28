"""Preserve frozen weights, result metadata and scripts in a verified immutable ZIP."""
from pathlib import Path
import hashlib,json,zipfile,datetime,sys
ROOT=Path(__file__).resolve().parents[2]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 folder=ROOT/'part3_improvement/results/frozen_backups';folder.mkdir(exist_ok=True)
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 dest=folder/f'fused_refiner_v2_snapshot_{stamp}.zip'
 exp=ROOT/'part3_improvement/results/scene_cv_5fold/fused_refiner_v2'
 summary=json.loads((exp/'test/test_summary.json').read_text())
 assert sha(exp/'test/predictions.h5')==summary['refined_predictions_sha256']
 members=json.loads((exp/'final_model/frozen.json').read_text())['models']
 for m in members:assert sha(exp/'final_model'/m['file'])==m['sha256']
 paths=list((ROOT/'part3_improvement/scripts').glob('*.py'))
 paths+=list((exp/'final_model').glob('*.json'))+[(exp/'final_model'/m['file']) for m in members]
 paths+=list((exp/'test').glob('*.json'))+list((exp/'test').glob('*.csv'))+[exp/'summary.json']
 for sub in ['scale_absrel_v1/test','residual_refiner_v1/test']:
  p=ROOT/'part3_improvement/results/scene_cv_5fold'/sub
  paths+=list(p.glob('*.json'))+list(p.glob('*.csv'))
 paths=sorted(set(p for p in paths if p.is_file()))
 manifest={'created_utc':stamp,'purpose':'Immutable frozen fused-model snapshot; raw prediction caches preserved at their original recorded paths',
 'files':[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths],
 'external_cache_references':{'final_raw_predictions':{'path':str(exp/'test/predictions.h5'),'sha256':summary['refined_predictions_sha256']},'original_raw_predictions_sha256':summary['original_test_cache_sha256'],'test_flip_cache_sha256':summary['test_flip_cache_sha256']}}
 with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for p in paths:z.write(p,str(p.relative_to(ROOT)))
  z.writestr('snapshot_manifest.json',json.dumps(manifest,indent=2))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for f in manifest['files']:assert hashlib.sha256(z.read(f['path'])).hexdigest()==f['sha256']
 (dest.with_suffix('.sha256')).write_text(sha(dest)+'  '+dest.name+'\n')
 print('SNAPSHOT_VERIFIED',dest,dest.stat().st_size,flush=True)
if __name__=='__main__':main()
