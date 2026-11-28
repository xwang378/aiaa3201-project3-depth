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
 lines=['# 5.3 优化实验记录与交付索引','',f'生成时间 UTC：{datetime.datetime.now(datetime.timezone.utc).isoformat()}。','',
 '## NYU 深度精度','', '| 方法 | AbsRel↓ | RMSE(m)↓ | δ1↑ |','|---|---:|---:|---:|']
 for r in table:lines.append(f"| {r['method']} | {r['absrel']:.6f} | {r['rmse_m']:.6f} | {100*r['delta1']:.3f}% |")
 lines += ['',f"固定缓存的融合模型相对原始基线 AbsRel 降低 {nyu['absrel_reduction_vs_raw_percent']:.3f}%。完整批量部署相对其新跑基线降低 {dep['absrel_reduction_vs_fresh_baseline_percent']:.3f}%。这两组比较各自使用相同图像、尺寸与评估掩码。",'',
 '开发：官方795张训练图像，按场景固定五折。全局尺度及残差网络均由开发集拟合；集成成员12/24轮和推理设置由开发分数选择后冻结。测试654张，crop[45:471,41:601]，GT有效区间(.001,10)m，预测评价时截断到此范围，每图等权，无测试尺度拟合。',
 '历史：早期版本的测试结果和案例已被查看。因此如实称为开发集选择、版本测试前冻结，不声称测试基准从未被查看。队友缓存与当前环境有小幅数值差异；完整部署新跑基线单独报告。','',
 '## 完整流程效率与部署取舍','', '| 执行方式 | 中位ms/张 | P95ms/张 | 峰值MiB |','|---|---:|---:|---:|']
 for k in ['baseline','serial','batched_flip','batched_channels_last']:
  r=prof[k];lines.append(f"| {k} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['gpu_peak_allocated_mib']:.3f} |")
 lines += ['',f"12张固定开发RGB、每种2轮测量、3次预热。GPU RTX A6000，PyTorch {data['efficiency']['torch']}。官方UniDepthV2 FP16、残差FP16、深度融合FP32；官方预处理/分辨率约束保持。批量翻转相对串行中位时间减少 {100*(1-prof['batched_flip']['median_ms']/prof['serial']['median_ms']):.2f}%，显存增加。",'',
 '以上含基础模型和修正网络计算以及官方预/后处理；排除加载、磁盘I/O、host transfer和评估。不要将早期18.6ms或93.6ms修正阶段耗时写成完整推理时间；不要相加不同实验的显存峰值。完整654张部署的计时见deployment_batched_v1/summary.json。','',
 '## Middlebury 双目','',f'同15个trainQ场景。场景曝光变体放同组，固定10张校准/5张留出。MAE候选只由校准结果选择，选中 `{selected}`。固定覆盖率方案严格保留原基线每个像素的有效/无效判定；替代匹配无效时回退基线，不用GT决定输出。',
 '', '| 范围 | 方法 | MAE px↓ | 有效覆盖率↑ |', '|---|---|---:|---:|']
 for split,title in [('held_out','5留出场景'),('all_15','全部15场景')]:
  for name,r in st['results'][split].items():lines.append(f"| {title} | {name} | {r['mae_px']:.5f} | {100*r['valid_fraction']:.3f}% |")
 lines += ['',f"另存WLS覆盖率方案：全部15场景覆盖率 {100*cov['baseline']['valid_fraction']:.2f}% -> {100*cov['color3_wls8000']['valid_fraction']:.2f}%，条件MAE {cov['baseline']['mae_px']:.3f} -> {cov['color3_wls8000']['mae_px']:.3f}px。它提供更多有效点，但不能宣称条件MAE改善。共同有效像素和所有GT上含无效惩罚的结果另列于其summary.json。",'',
 '历史：WLS留出结果在后续固定覆盖率协议修订前已查看，修订记录中已注明。全部15张包含校准图像，不能当作新的独立测试集。双目与NYU评价是不同任务。','',
 '## 视频效果与额外成本','', '共70帧，24fps；老师规则为不足100帧使用全部。基础DA V2 Small及VDA Small均保持原分辨率、FP16与原始相对深度语义。改进采用光流前后向检查、光度一致性、深度分歧门限及边缘衰减；离线对称融合，不做逐帧尺度对齐。',
 '', '| 方法 | 原始warp代理↓ | 全分辨率融合↓ | 半分辨率融合↓ | 半分辨率后处理ms/帧 |', '|---|---:|---:|---:|---:|']
 for r in v['proxy_results']:lines.append(f"| {r['method']} | {r['flow_consistency_proxy_original']:.8f} | {r['full_resolution_fusion_proxy']:.8f} | {r['flow_consistency_proxy_refined']:.8f} | {r['amortized_flow_and_fusion_ms_per_frame']:.3f} |")
 lines += ['', '两种光流分辨率统一用全分辨率RGB/光流掩码评估，掩码不随深度候选改变。半分辨率光流插值回原图并按比例放大向量，深度网络和输出尺寸不变。部署时间不包括仅用于共同评价的全分辨率光流。所有改进沿用各自原始方法整段视频的固定min/max，颜色不代表共享米制尺度。',
 'warp残差只是时间一致性代理；没有视频深度GT，不证明米制准确度或人眼观感。报告相对原预测改变量、Sobel幅度及光流掩码覆盖率，检查快速运动、遮挡和边缘拖影。','',
 '## 应用与定性分析','', '固定NYU959例图保留，焦距阈值2m、过渡1m、Gaussian sigma12px。比较原始/尺度/旧残差/最终集成四种深度，同一参数，同一焦点轨迹。另比较常规全图模糊与背景掩码归一化卷积，避免前景颜色进入背景模糊核。',
 '', '| 深度 | 全654图alpha MAE↓ | 常规模糊渲染MAE↓ | 背景归一化渲染MAE↓ |', '|---|---:|---:|---:|']
 for k,r in app['all_654_images_equal_weight'].items():lines.append(f"| {k} | {r['alpha_mae']:.6f} | {r['legacy_render_mae_0_1']:.6f} | {r['background_only_render_mae_0_1']:.6f} |")
 lines += ['', 'alpha MAE相对GT深度导出的混合权重；渲染MAE相对GT权重+背景归一化渲染得到的合成参考，RGB误差归一化到0-1。两者均非一般人眼感知质量指标，不用于模型选择。完整同图959和每图结果另存。',
 '定性图包含RGB、GT、原始/尺度/旧残差/最终深度与误差，使用统一0-10m深度色标和0-2m误差色标；展示中位图、最大改善、三个最终最难图、三个最大退化图及最高误差局部放大。案例是评估后的诊断选择，无训练回流。','',
 '## 运行与文件','', '从项目根目录、project3_51环境运行。新的结果目录拒绝覆盖已有内容；完整命令和源码随归档保存。',
 '```bash','source /opt/miniconda3/etc/profile.d/conda.sh','conda activate project3_51','cd ~/projects/proj3_team','python part3_improvement/scripts/infer_optimized_depth.py --image /path/to/rgb.png --out /path/to/new_output --preset ensemble','```',
 '', '`--preset scalar`计算成本最低；`refiner`使用单方向基础模型和12轮残差头；`ensemble`使用批量双方向基础模型与12/24轮残差集成。三个选项都使用冻结模型与固定米制尺度，无GT输入。',
 '本次实验脚本：stereo_explore.py、stereo_fixed_coverage.py、video_flow_refine.py、video_flow_halfres.py、benchmark_pipeline.py、evaluate_batched_deployment.py、make_final_evidence.py、infer_optimized_depth.py、save_experiment_snapshot.py、package_optimization.py。',
 'WLS依赖在part3_improvement/runtime/cvcontrib，以OpenCV4.10.0.84独立--target安装；未替换现有模型环境的OpenCV。','',
 '## 引用与来源','', '- OpenCV StereoSGBM and confidence WLS: https://docs.opencv.org/4.10.0/d9/d51/classcv_1_1ximgproc_1_1DisparityWLSFilter.html', '- OpenCV Farneback optical flow: https://docs.opencv.org/doc/doxygen/html/dc/d6b/group__video__track.html','- UniDepth/UniDepthV2: https://github.com/lpiccinelli-eth/UniDepth','- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2','- Video Depth Anything: https://github.com/DepthAnything/Video-Depth-Anything','', '最终报告还应按课程手册引用数据集、SGM、基础模型与其他借用组件。这里保存实验材料，未发布GitHub、arXiv或课程提交。']
 lines += ['', '## 补充：多方向SGM与RAFT-Small', '']
 multi=read(RESULTS/'stereo_multidirectional_v1/summary.json');choice=multi['selected']
 lines += [f'多方向SGM按原十个校准场景选择，选中`{choice}`。全部输出保持原始基线有效掩码；HH候选增加多方向代价聚合。所有修订的留出查看历史保留在protocol.json，不能称为从未检查的测试集。', '', '| 范围 | 方法 | MAE px↓ | 覆盖率↑ | CPU秒/对 |', '|---|---|---:|---:|---:|']
 for split in ['held_out','all_15']:
  for name,r in multi['results'][split].items():lines.append(f"| {split} | {name} | {r['mae_px']:.5f} | {100*r['valid_fraction']:.3f}% | {r['seconds']:.4f} |")
 raft=read(RESULTS/'video_flow_v3_raftsmall/summary.json')
 lines += ['', 'RAFT-Small使用官方torchvision C_T_V2权重，RGB360x640、FP32、原/逆向成对批量、12次更新。固定融合门限与原实验相同。代理评价仍使用统一全分辨率Farneback/RGB掩码，它并非真实光流GT，可能偏向其自身对应误差。', '', '| 原深度 | 原始代理 | RAFT融合代理 | RAFT+CPU融合ms/帧 |', '|---|---:|---:|---:|']
 for r in raft['proxy_results']:lines.append(f"| {r['method']} | {r['flow_consistency_proxy_original']:.8f} | {r['flow_consistency_proxy_refined']:.8f} | {r['amortized_flow_and_fusion_ms_per_frame']:.3f} |")
 lines += [f"RAFT额外阶段峰值显存：{raft['raft_peak_allocated_mib']:.2f}MiB；双向流每对中位时间{raft['raft_median_ms_per_bidirectional_pair']:.3f}ms。不包含基础深度模型，不能将两个独立峰值相加。", '', '## 当前环境的视频基线与最终演示', '']
 lines += ['视频基础模型的精度/速度引用队友原始缓存与其metadata.json（PyTorch2.8.0+cu128）；本轮仅重跑其上的光流后处理。当前环境的两种视频基础模型重跑草稿未执行，不能把跨环境基础模型耗时与本轮后处理直接混成同一次完整测速。', '', '最终四栏演示为RGB / 逐帧DA V2 / VDA / VDA+半分辨率融合，沿用同一基础缓存；RAFT分支另存。标注清楚的双目图、应用渲染消融和可编辑矢量路线图在delivery_figures_v1。', '', '定性检查与失败分类另见docs/qualitative_review_zh.md；逐图指标和所有候选结果均保留。', '', '时间记录：最初约定为4小时；后续当前时钟检查已超过该窗口，因此本轮停止新增优化，只进行现有结果核验、渲染和归档。没有把未执行草稿写为完成结果。', '', '补充来源：', '- https://docs.opencv.org/4.10.0/d2/d85/classcv_1_1StereoSGBM.html', '- https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.optical_flow.raft_small.html']
 report='\n'.join(lines)+'\n';(RELEASE/'results_5_3_zh.md').write_text(report,encoding='utf-8')
 doc=ROOT/'part3_improvement/docs';doc.mkdir(exist_ok=True);(doc/'optimization_complete_20261115_results_zh.md').write_text(report,encoding='utf-8')
 readme=ROOT/'part3_improvement/README.md';backup=ROOT/'part3_improvement/README_before_optimization.md'
 if readme.exists() and not backup.exists():backup.write_bytes(readme.read_bytes())
 readme.write_text('# 5.3 改进与部署\n\n本次完整结果与命令见 [实验记录](docs/optimization_complete_20261115_results_zh.md)。\n\n主方法：按场景分组开发集选择的尺度+轻量残差集成，另有批量翻转部署优化。\nMiddlebury固定覆盖率、WLS覆盖率取舍及视频光流融合的控制实验分别保存在results/对应目录。\n原始5.1/5.2、早期版本结果及冻结记录均保留。\n\nRGB输入推理：`python part3_improvement/scripts/infer_optimized_depth.py --image INPUT --out NEW_DIR --preset ensemble`（从项目根目录运行）。\n',encoding='utf-8')
 sources=[ROOT/'part3_improvement/scripts',doc,RESULTS/'pipeline_efficiency_v1',RESULTS/'deployment_batched_v1',RESULTS/'stereo_explore_v1',RESULTS/'stereo_fixed_coverage_v1',RESULTS/'video_flow_v1',RESULTS/'video_flow_v2_halfres',RESULTS/'scene_cv_5fold/fused_refiner_v2/evidence_v1',RESULTS/'scene_cv_5fold/fused_refiner_v2/final_model',RESULTS/'scene_cv_5fold/fused_refiner_v2/test',ROOT/'part1_baseline/results/video']
 sources += [RESULTS/'stereo_multidirectional_v1',RESULTS/'video_flow_v3_raftsmall',RESULTS/'delivery_figures_v1',RESULTS/'deployment_cli_smoke_v1']
 allowed={'.py','.md','.json','.csv','.png','.jpg','.mp4','.pt','.svg'}
 if args.stage=='final':allowed|={'.npz','.npy'}
 from importlib import metadata
 import platform
 env={'python':platform.python_version(),'platform':platform.platform(),'packages':sorted([{'name':d.metadata.get('Name','unknown'),'version':d.version} for d in metadata.distributions()],key=lambda d:d['name'].lower())}
 (RELEASE/'environment.json').write_text(json.dumps(env,indent=2))
 files={RELEASE/'results_5_3_zh.md',RELEASE/'nyu_results.csv',RELEASE/'environment.json',readme,backup}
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
