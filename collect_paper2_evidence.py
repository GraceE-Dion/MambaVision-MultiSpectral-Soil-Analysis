#!/usr/bin/env python3
"""Read-only Paper 2 Phase 8A/8B/8C evidence collection (stdlib only).
Run from the Paper 2 cluster repo: python /path/to/collect_paper2_evidence.py --repo "$PWD".
Writes a new timestamped evidence directory and ZIP outside the source repository.
No Git, GPU, model loading, training, dataset alteration or deletion.
"""
import argparse, csv, hashlib, json, os, re, shutil, sys, zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS = {"12_background_roi_experiment.py", "13_confound_characterization.py", "13a_heldout_feasibility_check.py", "13d_check_v4_uv_pairing.py", "13e_phase8c_generate_composites.py", "13k_verify_repair_success.py", "13m_eval_classifier_sanitized.py", "13p_phase8c_full_sweep_integrity_check.py", "13q_phase8c_composite_evaluation.py", "13q_preflight_check.py", "13q_detector_checkpoint_discovery.py", "phase8b_evaluate.py", "phase8c_evaluation_design_review.md"}
RUNS = {"8B.1": "yolov8s_8B1_pretrained_v2", "8B.2": "yolov8s_8B1_pretrained", "8B.3": "mambayolo_t_8B3_scratch"}
EXTS={'.json','.jsonl','.csv','.yaml','.yml','.log','.txt','.out','.err','.md'}
PRUNE={'.git','.cache','__pycache__','.venv','venv','node_modules','images','labels','weights','repaired_donors','masking_conditions','site-packages','wandb','.conda','miniconda3','anaconda3','checkpoints','vit_cluster_checkpoints'}
NAME_RE=re.compile(r'phase.?8[abc]|8b[123]|held.?out|ordinal|context_radius|source_probe|background_roi|overlay|saniti[sz]|leakage|pairing|integrity|checkpoint_discovery|laser_remov|composite_eval|finding2',re.I)

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def readjson(p):
    with p.open(encoding='utf-8') as f: return json.load(f)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    p.add_argument('--root',type=Path,default=Path('/data/Grace'))
    p.add_argument('--extra-root',type=Path,action='append',default=[],help='Additional location for result logs, repeatable')
    p.add_argument('--output-parent',type=Path,default=Path.home()/'paper2_evidence_exports')
    p.add_argument('--max-mb',type=int,default=80,help='Maximum size per evidence text file; oversized files listed, not copied')
    a=p.parse_args(); repo=a.repo.expanduser().resolve(); root=a.root.expanduser().resolve(); parent=a.output_parent.expanduser().resolve()
    if not (repo/'13_confound_characterization.py').is_file(): p.error(f'--repo must point to the Paper 2 script directory; missing 13_confound_characterization.py in {repo}')
    if parent==repo or repo in parent.parents: p.error('Output parent must be outside the source repository')
    if not root.is_dir(): p.error(f'Cluster root does not exist: {root}')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); parent.mkdir(parents=True,exist_ok=True); out=parent/f'paper2_evidence_{stamp}'; out.mkdir(exist_ok=False)
    roots=[repo,root]+[x.expanduser().resolve() for x in a.extra_root]; roots=list(dict.fromkeys(roots)); manifest=[]; skipped=[]; errors=[]; seen=set(); sources=[]
    def capture(path,tag,base):
        try:
            if path.is_symlink() or not path.is_file(): return
            canonical=path.resolve()
            if canonical in seen: return
            seen.add(canonical); size=path.stat().st_size
            if size>a.max_mb*1024**2: skipped.append({'path':str(path),'bytes':size,'reason':'size limit'});return
            if size==0: skipped.append({'path':str(path),'bytes':size,'reason':'empty file'});return
            # Only copy selected text artifacts, never credentials, weights, images or datasets.
            if re.search(r'(^|[._-])(secret|token|credential|password|api[_-]?key)([._-]|$)',path.name,re.I): return
            # Fail closed if content cannot be decoded as text.
            with path.open('r',encoding='utf-8') as f:
                for _ in f: pass
            dest=out/'files'/tag/path.relative_to(base); dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
            if sha256(path)!=sha256(dest): errors.append(f'File changed during collection: {path}');dest.unlink();return
            manifest.append({'source':str(path),'bundle_path':str(dest.relative_to(out)),'bytes':size,'sha256':sha256(dest),'mtime_utc':datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat()});sources.append(path)
        except (OSError,UnicodeError,ValueError) as e: errors.append(f'{path}: {e}')
    for i,base in enumerate(roots):
        if not base.is_dir(): errors.append(f'Missing search root: {base}');continue
        tag=f'{i:02d}_{base.name or "root"}'
        for d,dirs,files in os.walk(base,followlinks=False,onerror=lambda e:errors.append(str(e))):
            dp=Path(d); rel=dp.relative_to(base)
            dirs[:]=sorted(x for x in dirs if x.lower() not in PRUNE and not x.startswith('.') and not x.lower().startswith(('master_','soil-moisture-dataset','paper2_evidence_','phase8c_pilot','pilot_')) and (dp/x).resolve()!=parent and not (dp/x).is_symlink())
            if i>0: dirs[:]=[x for x in dirs if (dp/x).resolve()!=repo]
            for n in sorted(files):
                path=dp/n; ext=path.suffix.lower(); low=str(rel/n).lower(); inrun=any(v.lower() in low for v in RUNS.values()); phase=bool(NAME_RE.search(low)); in_eval=('eval_raw' in low or 'eval_summary' in low)
                if n in SCRIPTS: capture(path,tag,base)
                elif ext in EXTS and (phase or inrun or in_eval):
                    # avoid thousands of generated per-image YOLO label text files and stale pilot output
                    if 'pre_stemfix' in low or 'pilot_finding' in low: continue
                    if n=='composite_metadata.json' and not ('/full/' in '/'+low+'/'): continue
                    capture(path,tag,base)
                elif ext in {'.log','.out','.err'} and ('slurm' in n.lower() or 'nohup' in n.lower()):
                    # Generic logs are copied only if they contain experiment-specific signatures.
                    try:
                        with path.open('r',encoding='utf-8',errors='replace') as f:
                            if any(NAME_RE.search(line) for line in f): capture(path,tag,base)
                    except OSError as e: errors.append(str(e))
    # Capture dataset configuration explicitly, without traversing the actual datasets.
    for data_dir in (root/"Master_Detection",root/"Master_Detection_overlay_sanitized"):
        for name in ("data.yaml","data.yml","dataset_counts.json","dataset_provenance.json"):
            capture(data_dir/name,"dataset_configs",root)
    # Frozen run inventory: record metadata and size, not model weights.
    run_inventory=[]
    for phase,name in RUNS.items():
        candidates={root/'Mamba-YOLO'/'output_dir'/'soil_moisture'/name}
        for f in sources:
            for d in f.parents:
                if d.name==name: candidates.add(d);break
        for d in sorted(candidates):
            if not d.is_dir(): continue
            best=d/'weights'/'best.pt'; record={'phase':phase,'run_dir':str(d),'checkpoint':str(best),'checkpoint_exists':best.is_file(),'checkpoint_bytes':best.stat().st_size if best.is_file() else None,'checkpoint_mtime_utc':datetime.fromtimestamp(best.stat().st_mtime,timezone.utc).isoformat() if best.is_file() else None,'configs':[str(d/n) for n in ('args.yaml','opt.yaml','hyp.yaml') if (d/n).is_file()]}
            cf=d/'results.csv'
            if cf.is_file():
                try:
                    with cf.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
                    record['csv_rows']=len(rows);record['final_epoch_row']={k.strip():v.strip() if isinstance(v,str) else v for k,v in rows[-1].items()} if rows else None
                except Exception as e: record['csv_error']=str(e)
            run_inventory.append(record)
    def find_name(pattern): return [str(x) for x in sources if re.fullmatch(pattern,x.name,re.I)]
    checks={
      '8A_ordinal_roi':find_name(r'ordinal_metrics_roi\.json'), '8A_ordinal_full':find_name(r'ordinal_metrics_full\.json'),
      '8A_heldout_v4':find_name(r'heldout_v4\.json'), '8A_heldout_v4UV':find_name(r'heldout_v4-UV\.json'), '8A_heldout_September':find_name(r'heldout_September\.json'),
      '8B_FP32_candidates':[str(x) for x in sources if re.match(r'phase8b_.*val_fp32_results\.json$',x.name,re.I)],
      '8C_sanitized_classifier':find_name(r'sanitized_classifier_baseline_check\.json'),
      '8C_full_manifest':[str(x) for x in sources if x.name=='composite_metadata.json' and x.parent.name=='full'],
      '8C_evaluation_summaries':[str(x) for x in sources if x.parent.name=='eval_summary' and x.suffix=='.json'],
      '8C_evaluation_raw':[str(x) for x in sources if x.parent.name=='eval_raw' and x.suffix=='.jsonl']}
    summaries=[]
    for path in sources:
        if path.name!='composite_metadata.json' or path.parent.name!='full':continue
        try:
            records=readjson(path); bydonor={r['donor_id']:r for r in records}; cond=Counter(r['condition'] for r in records); targets={c:len({r['target_id'] for r in records if r['condition']==c}) for c in ('A','B','C')}
            violations=sum(not ((r['condition']=='A' and r['target_source']==r['donor_source'] and r['target_class']==r['donor_class']) or (r['condition']=='B' and r['target_source']==r['donor_source'] and r['target_class']!=r['donor_class']) or (r['condition']=='C' and r['target_source']!=r['donor_source'] and r['target_class']!=r['donor_class'])) for r in records)
            summaries.append({'manifest':str(path),'records':len(records),'targets':len({r['target_id'] for r in records}),'conditions':dict(cond),'eligible_targets':targets,'unique_donors':len(bydonor),'tier_counts':dict(Counter(str(r.get('repair_tier')) for r in bydonor.values())),'support_counts':dict(Counter(str(r.get('repair_candidate_support')) for r in bydonor.values())),'weak_support_from_count':sum(isinstance(r.get('repair_candidate_count'),int) and r['repair_candidate_count']<=3 for r in bydonor.values()),'stored_roi_flag_failures':sum(r.get('roi_integrity_ok') is not True for r in records),'nonadmissible_or_missing_flag':sum(r.get('repair_admissible') is not True for r in bydonor.values()),'abc_metadata_violations':violations,'duplicate_composite_ids':len(records)-len({r['composite_id'] for r in records}),'fields_missing_or_null':{k:sum(r.get(k) is None for r in records) for k in ['target_modality','donor_modality','donor_rep','donor_index','target_bbox','repair_candidate_support']},'scope':'Manifest-only verification; not independent pixel comparison.'})
        except Exception as e:errors.append(f'Manifest summary failed: {path}: {e}')
    report={'repo':str(repo),'search_roots':[str(x) for x in roots],'collected_count':len(manifest),'expected_evidence':checks,'frozen_run_inventory':run_inventory,'full_composite_manifest_summaries':summaries,'skipped':skipped,'errors':errors,'note':'A missing file means not found in the searched paths, not necessarily an unrun experiment. No checkpoints copied; run names are historical identifiers, not proof of initialization.'}
    (out/'evidence_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(out/'file_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    lines=['PAPER 2 EVIDENCE COLLECTION',f'Repository: {repo}',f'Collected: {len(manifest)} files','']+[f'{k}: {len(v)} candidate file(s)' for k,v in checks.items()]+['',f'Run directories found: {len(run_inventory)}',f'Full manifests summarized: {len(summaries)}',f'Skipped: {len(skipped)}; errors: {len(errors)}','See evidence_report.json and file_manifest.json for full paths and limitations.']
    (out/'READ_ME_FIRST.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file(): z.write(path,path.relative_to(out))
    print('\n'.join(lines));print(f'\nEvidence folder: {out}\nUPLOAD THIS ZIP: {archive}')
    return 0
if __name__=='__main__':sys.exit(main())
