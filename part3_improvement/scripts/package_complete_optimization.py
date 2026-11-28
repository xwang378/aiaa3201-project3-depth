"""Create a checked review bundle or final depth_results.zip from completed experiments."""
from pathlib import Path
import argparse,json,csv,hashlib,zipfile,datetime
ROOT=Path(__file__).resolve().parents[2];RESULTS=ROOT/'part3_improvement/results';RELEASE=RESULTS/'release_20261115'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['review','final']);args=ap.parse_args();RELEASE.mkdir(exist_ok=True)
 paths={'nyu':RESULTS/'scene_cv_5fold/fused_refiner_v2/test/test_summary.json','deployment':RESULTS/'deployment_batched_v1/summary.json','efficiency':RESULTS/'pipeline_efficiency_v1/summary.json','stereo':RESULTS/'stereo_fixed_coverage_v1/summary.json','stereo_coverage':RESULTS/'stereo_explore_v1/summary.json','video':RESULTS/'video_flow_v1/summary.json','video_fast':RESULTS/'video_flow_v2_halfres/summary.json','application':RESULTS/'scene_cv_5fold/fused_refiner_v2/evidence_v1/application/summary.json'}
 data={k:read(p) for k,p in paths.items()};nyu=data['nyu'];dep=data['deployment'];st=data['stereo'];v=data['video_fast'];app=data['application']
 assert dep['images']==654 and data['video']['verified_output_frames']==v['verified_output_frames']==70
 assert data['nyu']['baseline_verified']
 table=[]
 for label,key in [('UniDepthV2 raw','baseline'),('Global scale','scalar'),('Residual refiner v1','previous_refiner'),('Fused ensemble v2 cached','refined')]:table.append({'method':label,**nyu[key],'data_source':'Identical teammate original raw test cache; same crop and654 images'})
 for label,key in [('Fresh original','fresh_baseline'),('Optimized batched ensemble','optimized')]:table.append({'method':label,**dep['results'][key],'data_source':'Fresh end-to-end RGB inference, same654 images; batch execution frozen on development speed screen'})
 with (RELEASE/'nyu_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 selected=st['selected'];ss=st['results']['all_15'];hold=st['results']['held_out'];prof=data['efficiency']['results'];cov=data['stereo_coverage']['results']['all_15']
 lines=['# Part 5.3 experiments and archived outputs','',f'Generated at {datetime.datetime.now(datetime.timezone.utc).isoformat()} UTC.','',
 '## NYU metric depth','', '| Method | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |','|---|---:|---:|---:|']
 for r in table:lines.append(f"| {r['method']} | {r['absrel']:.6f} | {r['rmse_m']:.6f} | {100*r['delta1']:.3f}% |")
 lines += ['',f"The fused model reduced AbsRel by {nyu['absrel_reduction_vs_raw_percent']:.3f}% against the cached raw baseline. Batched deployment reduced it by {dep['absrel_reduction_vs_fresh_baseline_percent']:.3f}% against a fresh baseline. Each comparison used the same images, resolution and evaluation mask.",'',
 'Development used the official 795 training images in five scene-grouped folds. We fitted the global scale and residual network on development data and froze epochs 12 and 24 and the inference settings after selection. The 654 test images received equal weight. We used crop [45:471,41:601], ground truth strictly between 0.001 and 10 m, and predictions clipped to that interval. Test images played no role in scale fitting.',
 'Earlier test scores and examples had been inspected. We selected this version on development data and froze it before its own test. Small differences between the teammate cache and the current environment motivated the separate fresh baseline.','',
 '## End-to-end compute and deployment','', '| Configuration | Median ms/image | P95 ms/image | Peak MiB |','|---|---:|---:|---:|']
 for k in ['baseline','serial','batched_flip','batched_channels_last']:
  r=prof[k];lines.append(f"| {k} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['gpu_peak_allocated_mib']:.3f} |")
 lines += ['',f"We measured 12 fixed development images twice after three warmups on an RTX A6000 with PyTorch {data['efficiency']['torch']}. UniDepthV2 and the residual head used FP16, and fusion used FP32. Official preprocessing and resolution constraints were retained. Batched flips reduced median latency by {100*(1-prof['batched_flip']['median_ms']/prof['serial']['median_ms']):.2f}% relative to serial inference and increased peak memory.",'',
 'Timing includes both networks and official preprocessing and postprocessing. Loading, disk I/O, host transfers and scoring are excluded. The earlier 18.6 and 93.6 ms timings cover refinement alone. Independent peak memory measurements cannot be added. Full-test deployment timings are in deployment_batched_v1/summary.json.','',
 '## Middlebury stereo','',f'Exposure variants stayed together in a fixed split of 10 calibration and five held-out trainQ pairs. Calibration MAE selected `{selected}`. Each output retains the baseline validity mask and falls back to the baseline when the alternative matcher fails. Ground truth is used only for scoring and selection on calibration scenes.',
 '', '| Split | Method | MAE (px) ↓ | Valid coverage ↑ |', '|---|---|---:|---:|']
 for split,title in [('held_out','Five held-out scenes'),('all_15','All 15 scenes')]:
  for name,r in st['results'][split].items():lines.append(f"| {title} | {name} | {r['mae_px']:.5f} | {100*r['valid_fraction']:.3f}% |")
 lines += ['',f"Across all 15 scenes, WLS increased coverage from {100*cov['baseline']['valid_fraction']:.2f}% to {100*cov['color3_wls8000']['valid_fraction']:.2f}%. Conditional MAE rose from {cov['baseline']['mae_px']:.3f} to {cov['color3_wls8000']['mae_px']:.3f} px. The WLS summary also reports common-valid-pixel error and error with a penalty for invalid predictions.",'',
 'WLS held-out results were inspected before the fixed-coverage protocol was revised. The 15-scene aggregate includes calibration scenes. These disparity scores describe a separate task from NYU metric depth.','',
 '## Video consistency and cost','', 'We used all 70 frames at 24 fps under the course rule for shorter clips. DA V2 Small and VDA Small retained their original resolution, FP16 settings and relative-depth outputs. Offline symmetric fusion uses forward/backward flow checks, photometric and depth thresholds and edge attenuation. Each prediction keeps its original scale.',
 '', '| Method | Raw warp error ↓ | Full-resolution fusion ↓ | Half-resolution fusion ↓ | Half-resolution CPU ms/frame |', '|---|---:|---:|---:|---:|']
 for r in v['proxy_results']:lines.append(f"| {r['method']} | {r['flow_consistency_proxy_original']:.8f} | {r['full_resolution_fusion_proxy']:.8f} | {r['flow_consistency_proxy_refined']:.8f} | {r['amortized_flow_and_fusion_ms_per_frame']:.3f} |")
 lines += ['', 'Both flow resolutions use the same full-resolution RGB/flow evaluation mask. Half-resolution flow is interpolated and its vectors rescaled to the original grid. Depth network inputs and outputs keep their dimensions. Deployment timing excludes flow computed solely for evaluation. Each method uses its original clip-wide display range.',
 'Warp residual measures temporal consistency on this clip. Video depth ground truth and human ratings are unavailable. We also record change from the original prediction, Sobel magnitude and mask coverage, and inspect fast motion, occlusions and trails.','',
 '## Application and qualitative assessment','', 'NYU 959 uses a 2 m focus plane, 1 m transition and Gaussian sigma of 12 px. Raw, scalar, previous residual and ensemble depths share a focus trajectory. A second ablation compares full-image blur with background-normalized convolution, which limits foreground color leakage.',
 '', '| Depth input | Alpha MAE, 654 images ↓ | Full-image blur MAE ↓ | Background-normalized render MAE ↓ |', '|---|---:|---:|---:|']
 for k,r in app['all_654_images_equal_weight'].items():lines.append(f"| {k} | {r['alpha_mae']:.6f} | {r['legacy_render_mae_0_1']:.6f} | {r['background_only_render_mae_0_1']:.6f} |")
 lines += ['', 'Alpha MAE compares blend weights to those derived from ground-truth depth. RGB MAE compares images on [0,1] against a synthetic background-normalized render. Neither proxy was used for model selection. Fixed-image and per-image scores are archived.',
 'Figures show RGB, ground truth, baseline, scale, previous residual, ensemble and errors. Depth spans 0–10 m and error spans 0–2 m. We show the median case, largest improvement, three hardest final cases, three largest regressions and crops of high-error regions. Cases were selected after evaluation.','',
 '## Reproduction','', 'Run from the project root in project3_51. Use a new output directory for each run. Commands and source files accompany the archive.',
 '```bash','source /opt/miniconda3/etc/profile.d/conda.sh','conda activate project3_51','cd ~/projects/proj3_team','python part3_improvement/scripts/infer_optimized_depth.py --image /path/to/rgb.png --out /path/to/new_output --preset ensemble','```',
 '', 'The scalar preset has the lowest compute cost. The refiner preset uses one base orientation and the epoch-12 head. The ensemble preset batches both base orientations and combines epochs 12 and 24. All three use frozen parameters and infer metric depth from RGB alone.',
 'Scripts include stereo_explore.py, stereo_fixed_coverage.py, video_flow_refine.py, video_flow_halfres.py, benchmark_pipeline.py, evaluate_batched_deployment.py, make_final_evidence.py, infer_optimized_depth.py, save_experiment_snapshot.py and package_optimization.py.',
 'For WLS we installed OpenCV contrib 4.10.0.84 under part3_improvement/runtime/cvcontrib using --target, keeping the model environment separate.','',
 '## References and implementations','', '- OpenCV StereoSGBM and confidence WLS: https://docs.opencv.org/4.10.0/d9/d51/classcv_1_1ximgproc_1_1DisparityWLSFilter.html', '- OpenCV Farneback optical flow: https://docs.opencv.org/doc/doxygen/html/dc/d6b/group__video__track.html','- UniDepth/UniDepthV2: https://github.com/lpiccinelli-eth/UniDepth','- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2','- Video Depth Anything: https://github.com/DepthAnything/Video-Depth-Anything','', 'The final report cites the datasets, stereo algorithm, pretrained networks and borrowed implementations. This document records the historical experiment.']
 lines += ['', '## Additional comparisons with multidirectional SGM and RAFT-Small', '']
 multi=read(RESULTS/'stereo_multidirectional_v1/summary.json');choice=multi['selected']
 lines += [f'The original 10 calibration scenes selected `{choice}`. Each candidate preserves the original validity mask. HH candidates aggregate costs in multiple directions. The protocol records which held-out results had already been inspected.', '', '| Split | Method | MAE (px) ↓ | Coverage ↑ | CPU seconds/pair |', '|---|---|---:|---:|---:|']
 for split in ['held_out','all_15']:
  for name,r in multi['results'][split].items():lines.append(f"| {split} | {name} | {r['mae_px']:.5f} | {100*r['valid_fraction']:.3f}% | {r['seconds']:.4f} |")
 raft=read(RESULTS/'video_flow_v3_raftsmall/summary.json')
 lines += ['', 'RAFT-Small uses torchvision C_T_V2 weights on 360×640 RGB in FP32, processing both directions together with 12 updates. Fusion thresholds match the earlier experiment. The common full-resolution Farneback/RGB mask may favor correspondences from that estimator. Ground-truth optical flow is unavailable.', '', '| Depth input | Original proxy | RAFT fusion proxy | RAFT and CPU fusion ms/frame |', '|---|---:|---:|---:|']
 for r in raft['proxy_results']:lines.append(f"| {r['method']} | {r['flow_consistency_proxy_original']:.8f} | {r['flow_consistency_proxy_refined']:.8f} | {r['amortized_flow_and_fusion_ms_per_frame']:.3f} |")
 lines += [f"The additional RAFT stage used {raft['raft_peak_allocated_mib']:.2f} MiB peak allocated memory and {raft['raft_median_ms_per_bidirectional_pair']:.3f} ms median per bidirectional pair. Base-model memory was measured separately.", '', '## Video baseline provenance and demonstration', '']
 lines += ['Video baseline predictions and timings come from the teammate cache and metadata.json with PyTorch 2.8.0+cu128. This run evaluated flow postprocessing. The proposed baseline rerun was never executed, so the separately measured stage times are reported individually.', '', 'The four-panel video shows RGB, frame-wise DA V2, VDA and VDA with half-resolution fusion using the same cached base depths. RAFT outputs are archived separately. See delivery_figures_v1 for stereo figures, rendering ablations and the editable pipeline diagram.', '', 'See docs/qualitative_review.md for the visual inspection and failure categories. Candidate and per-image scores are available with the outputs.', '', 'The experiments exceeded the original four-hour window. Subsequent work verified, rendered and archived existing results.', '', 'Additional references', '- https://docs.opencv.org/4.10.0/d2/d85/classcv_1_1StereoSGBM.html', '- https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.optical_flow.raft_small.html']
 report='\n'.join(lines)+'\n';(RELEASE/'results_5_3.md').write_text(report,encoding='utf-8')
 doc=ROOT/'part3_improvement/docs';doc.mkdir(exist_ok=True);(doc/'optimization_complete_20261115_results.md').write_text(report,encoding='utf-8')
 readme=ROOT/'part3_improvement/README.md';backup=ROOT/'part3_improvement/README_before_optimization.md'
 if readme.exists() and not backup.exists():backup.write_bytes(readme.read_bytes())
 readme.write_text('# Part 5.3 refinement and deployment\n\nSee the [historical experiment record](docs/optimization_complete_20261115_results.md) for results and commands.\n\nThis historical version combined scene-grouped scale calibration and a lightweight residual ensemble with batched flip inference.\nThe results directory contains the matched-coverage Middlebury, WLS coverage and video flow fusion experiments.\nBaseline results from Parts 5.1 and 5.2, earlier improvements and frozen records are archived.\n\nRun RGB inference from the project root with `python part3_improvement/scripts/infer_optimized_depth.py --image INPUT --out NEW_DIR --preset ensemble`.\n',encoding='utf-8')
 sources=[ROOT/'part3_improvement/scripts',doc,RESULTS/'pipeline_efficiency_v1',RESULTS/'deployment_batched_v1',RESULTS/'stereo_explore_v1',RESULTS/'stereo_fixed_coverage_v1',RESULTS/'video_flow_v1',RESULTS/'video_flow_v2_halfres',RESULTS/'scene_cv_5fold/fused_refiner_v2/evidence_v1',RESULTS/'scene_cv_5fold/fused_refiner_v2/final_model',RESULTS/'scene_cv_5fold/fused_refiner_v2/test',ROOT/'part1_baseline/results/video']
 sources += [RESULTS/'stereo_multidirectional_v1',RESULTS/'video_flow_v3_raftsmall',RESULTS/'delivery_figures_v1',RESULTS/'deployment_cli_smoke_v1']
 allowed={'.py','.md','.json','.csv','.png','.jpg','.mp4','.pt','.svg'}
 if args.stage=='final':allowed|={'.npz','.npy'}
 from importlib import metadata
 import platform
 env={'python':platform.python_version(),'platform':platform.platform(),'packages':sorted([{'name':d.metadata.get('Name','unknown'),'version':d.version} for d in metadata.distributions()],key=lambda d:d['name'].lower())}
 (RELEASE/'environment.json').write_text(json.dumps(env,indent=2))
 files={RELEASE/'results_5_3.md',RELEASE/'nyu_results.csv',RELEASE/'environment.json',readme,backup}
 extra=[RESULTS/'scene_cv_5fold/folds.json',RESULTS/'scene_cv_5fold/fused_refiner_v2/summary.json',RESULTS/'scene_cv_5fold/residual_refiner_v1/summary.json',RESULTS/'scene_cv_5fold/residual_refiner_v1/inference_screen_v1/summary.json',RESULTS/'scene_cv_5fold/scale_absrel_v1/cross_validation/summary.json',ROOT/'part2_reproduction/results/nyu/summary.json',ROOT/'part2_reproduction/results/nyu/per_image_metrics.csv']
 files.update(f for f in extra if f.is_file())
 for source in sources:
  for f in source.rglob('*'):
   if f.is_file() and f.suffix in allowed and '__pycache__' not in f.parts:files.add(f)
 if args.stage=='final':
  import h5py,numpy as np
  cases=read(RESULTS/'scene_cv_5fold/fused_refiner_v2/evidence_v1/case_manifest.json')['cases']
  caseids={int(x['row']['nyu_index_0based']) for x in cases}|{959}
  with h5py.File(RESULTS/'deployment_batched_v1/predictions.h5','r') as depcache,h5py.File(RESULTS/'scene_cv_5fold/fused_refiner_v2/test/predictions.h5','r') as fusedcache,h5py.File(ROOT/'part2_reproduction/results/nyu/predictions.h5','r') as basecache:
   ids=depcache['nyu_index_0based'][:];positions=[i for i,x in enumerate(ids) if int(x) in caseids]
   assert len(positions)==len(caseids) and bool(depcache.attrs['complete'])
   subset=RELEASE/'nyu_representative_depths.npz'
   np.savez_compressed(subset,nyu_index_0based=ids[positions],test_position=np.array(positions),optimized_depth_m=depcache['depth_m'][positions],fresh_baseline_depth_m=depcache['fresh_baseline_depth_m'][positions],frozen_cached_ensemble_depth_m=fusedcache['depth_m'][positions],raw_teammate_depth_m=basecache['depth_m'][positions])
  files.add(subset)
  refs={'full_test_images':654,'full_deployment_h5_path':str(RESULTS/'deployment_batched_v1/predictions.h5'),'full_deployment_h5_sha256':dep['prediction_sha256'],'full_frozen_cached_h5_path':str(RESULTS/'scene_cv_5fold/fused_refiner_v2/test/predictions.h5'),'full_frozen_cached_h5_sha256':nyu['refined_predictions_sha256'],'archive_subset_indices_0based':sorted(caseids),'note':'Complete654-image caches remain on server. ZIP contains representative float depths plus full70-frame video floats and all15 selected stereo floats; it does not duplicate multi-gigabyte complete NYU caches.'}
  (RELEASE/'complete_cache_references.json').write_text(json.dumps(refs,indent=2));files.add(RELEASE/'complete_cache_references.json')
 name='optimization_review_final.zip' if args.stage=='review' else 'depth_results.zip';dest=RELEASE/name
 manifest={'stage':args.stage,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':[],'large_cache_policy':'Review excludes raw floating point caches; final includes representative NYU floating-point NPZ, complete-cache paths+SHA256 references, all selected stereo NPZs and full video NPZs. Original datasets/pretrained base checkpoints not bundled.'}
 with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for f in sorted(files):
   label=str(f.relative_to(ROOT));h=sha(f);manifest['files'].append({'path':label,'sha256':h,'bytes':f.stat().st_size})
   z.write(f,label,compress_type=zipfile.ZIP_STORED if f.suffix in {'.h5','.npz','.mp4','.jpg','.png','.pt'} else zipfile.ZIP_DEFLATED)
  z.writestr('archive_manifest.json',json.dumps(manifest,indent=2))
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 digest=sha(dest);(dest.with_suffix('.zip.sha256')).write_text(digest+'  '+name+'\n')
 (RELEASE/f'{args.stage}_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('PACKAGE_VERIFIED',dest,dest.stat().st_size,digest,flush=True)
if __name__=='__main__':main()
