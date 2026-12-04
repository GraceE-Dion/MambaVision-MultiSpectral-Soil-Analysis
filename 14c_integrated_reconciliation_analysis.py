#!/usr/bin/env python3
"""Consolidated 14C/14D: read-only source verification and descriptive reanalysis.
No model loading, inference, training, dataset rebuilding, or modifications to old results.
Run from the seven-source repository root. Existing approved archives are inputs.
"""
import argparse, collections as C, hashlib, json, math, statistics as S, tarfile
from pathlib import Path
import sys
import yaml

APPROVED = {
 'five_seven_reconciliation_v1.tar.gz':'4cbf0f40dd99a45d5f1b3a8a6ada20a77ba9903638ae7e27c8b942d70ee480b4',
 'perceptual_hash_v1_evidence.tar.gz':'9b6856013c0b76f24901cc583ed4a20d086bb18ed3a2331d81ada3a0b58f890e',
 'laser_removal_v2_evaluation.tar.gz':'bea8b71c5bd7516b720065f871b3df4df9d1f5f57040978adfee8372ab8abe89',
 'phase8c_v2_1_full_evidence.tar.gz':'17f1a797a39c32df9d861b1cfcfe76677e7a3265acb514e4768beb7b1330b085',
}
HELD='phase8a_heldout_reevaluation_20261204T190138104119Z.json'
HELD_SHA='c27347a1e84b17ceffed6cac53696bd487a561405ce895beea92b46e275ccfe8'
INV_SHA='3536b9d31ffeac485b2bf518f76900b04230775532463d02c8af0d0b3924e7cc'
COMMON={'v4','v4-UV','v4-IR','IR','5sagf'}
MODELS=('classifier','yolo_pretrained','yolo_scratch','mamba_yolo')
CONDS=('original','roi_black','padded_black','reconstructed')
SPLITS=('train','validation','test')
LEVEL_MAP={str(i):i for i in range(11)}|{f'Level_{i}':i for i in range(11)}|{'soil-moisture-1.0':1,'soil-moisture-2.0':2,'soil-moisture-3.0':3,'soil-moisture-5.0':5,'soil-moisture-8.2':8}

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def groups(rows,key):
    d=C.defaultdict(list)
    for r in rows:d[key(r)].append(r)
    return dict(d)
def unique(rows,key):
    d=groups(rows,key);need(all(len(v)==1 for v in d.values()),'Duplicate join key');return {k:v[0] for k,v in d.items()}
def mean(xs):
    xs=list(xs);return S.mean(xs) if xs else None
def read_archive(root,name,member):
    p=root/name;need(p.is_file(),f'Missing approved archive: {p}');need(sha(p)==APPROVED[name],f'Archive hash mismatch: {p}')
    with tarfile.open(p,'r:gz') as t:
        m=[x for x in t.getmembers() if x.name==member];need(len(m)==1 and m[0].isfile(),f'Invalid member: {member}')
        return t.extractfile(m[0]).read()
def load_bundle(root,name,members):
    p=root/name;need(p.is_file(),f'Missing approved archive: {p}');need(sha(p)==APPROVED[name],f'Archive hash mismatch: {p}')
    with tarfile.open(p,'r:gz') as t:
        result={}
        for member in members:
            m=[x for x in t.getmembers() if x.name==member];need(len(m)==1 and m[0].isfile(),f'Invalid member: {member}')
            result[member]=t.extractfile(m[0]).read()
        return result
def jsonl(b):return [json.loads(x) for x in b.splitlines() if x.strip()]
def identity(r):return r['source'],r['id']
def metrics(rows):
    # Each input is a file/observation, then equal weight per original content group.
    by=groups(rows,lambda r:r['content'])
    return {'n_files_or_observations':len(rows),'n_content_groups':len(by),
      'file_accuracy':mean(r['correct'] for r in rows),'unique_content_mean_accuracy':mean(mean(r['correct'] for r in v) for v in by.values()),
      'file_mae':mean(abs(r['pred']-r['level']) for r in rows if r.get('pred') is not None),
      'unique_content_mean_mae':mean(x for v in by.values() if (x:=mean(abs(r['pred']-r['level']) for r in v if r.get('pred') is not None)) is not None)}
def cohort(rows):
    return {k:metrics(v) for k,v in {'all':rows,'common':[r for r in rows if r['source'] in COMMON], 'additional':[r for r in rows if r['source'] not in COMMON]}.items()}

def raw_gate(inv,raw,master,crops,cropinv):
    """Verify every included raw image and the currently frozen whole/crop files."""
    records=[]; issues=[]; yaml_cache={}
    for i,r in enumerate(inv):
        prefix=r['file'][:-len(r['id'])-1];need(r['file']==prefix+'_'+r['id'],'Malformed source identifier')
        split='valid' if r['split']=='validation' else r['split']; base=raw/prefix
        rp=base/split/'images'/r['id']; lp=base/split/'labels'/Path(r['id']).with_suffix('.txt').name
        mp=master/r['rel']; cr=cropinv[identity(r)]; cp=crops/cr['rel']
        rec={'rel':r['rel'],'source':r['source'],'split':r['split'],'level':r['level'],'raw_path':str(rp),'label_path':str(lp),'expected_sha256':r['sha256']}
        try:
            rec.update(raw_sha256=sha(rp),master_sha256=sha(mp),crop_sha256=sha(cp))
            if not rec['raw_sha256']==rec['master_sha256']==r['sha256']:issues.append({'rel':r['rel'],'issue':'raw/master/manifest byte mismatch'})
            if rec['crop_sha256']!=cr['sha256']:issues.append({'rel':r['rel'],'issue':'crop hash mismatch'})
        except OSError as e:issues.append({'rel':r['rel'],'issue':str(e)})
        # Annotation differences reported separately, not used to redefine truth.
        try:
            if prefix not in yaml_cache:
                yp=base/'data.yaml'; y=yaml.safe_load(yp.read_text());yaml_cache[prefix]=(y['names'],sha(yp))
            names,yh=yaml_cache[prefix]; boxes=[]; rec['source_yaml_sha256']=yh; rec['label_sha256']=sha(lp)
            for line in lp.read_text().splitlines():
                if not line.strip():continue
                vals=line.split();need(len(vals)==5,'Non-box annotation'); c=int(vals[0]); xy=list(map(float,vals[1:]));need(all(math.isfinite(x) for x in xy) and all(0<=x<=1 for x in xy) and xy[2]>0 and xy[3]>0,'Invalid coordinates')
                name=names[c] if isinstance(names,list) else names.get(c,names.get(str(c)))
                need(str(name) in LEVEL_MAP,f'Unmapped class name {name}');boxes.append([LEVEL_MAP[str(name)],*xy])
            need(boxes,'Empty label');rec['mapped_boxes']=boxes;rec['first_label_matches_master']=boxes[0][0]==r['level']
        except (OSError,ValueError,KeyError,IndexError,TypeError,RuntimeError,yaml.YAMLError) as e:rec['annotation_issue']=str(e)
        records.append(rec)
        if (i+1)%200==0:print(f'Raw verification {i+1}/{len(inv)}',flush=True)
    return records,issues

def duplication(inv,rawrows):
    by=groups(inv,lambda r:r['sha256']); raw=unique(rawrows,lambda r:r['rel']); duplicates=[]
    for h,v in by.items():
        if len(v)<2:continue
        ann=[raw[r['rel']] for r in v]; valid=all('mapped_boxes' in a for a in ann)
        exact=all(a.get('label_sha256')==ann[0].get('label_sha256') for a in ann) if valid else None
        norm=all(sorted(a['mapped_boxes'])==sorted(ann[0]['mapped_boxes']) for a in ann) if valid else None
        duplicates.append({'sha256':h,'members':v,'raw_sha_matches':all(a.get('raw_sha256')==h for a in ann),'annotation_bytes_equal':exact,'mapped_annotation_geometry_equal':norm})
    return {'n_files':len(inv),'unique_contents':len(by),'duplicate_groups':len(duplicates),'duplicate_excess':len(inv)-len(by),
      'cross_split_groups':sum(len({r['split'] for r in g['members']})>1 for g in duplicates),
      'mixed_level_groups':sum(len({r['level'] for r in g['members']})>1 for g in duplicates),
      'source_patterns':dict(C.Counter('+'.join(sorted({r['source'] for r in g['members']})) for g in duplicates)),
      'by_split':{s:{'files':sum(r['split']==s for r in inv),'unique_contents':len({r['sha256'] for r in inv if r['split']==s})} for s in SPLITS},
      'annotation_group_counts':dict(C.Counter(str(g['mapped_annotation_geometry_equal']) for g in duplicates)),
      'groups':duplicates}

def detector_inventory(root, expected):
    """Compare existing detector image/label files with classification originals.
    No use of these labels as replacement truth for previous detector predictions.
    """
    if not root.is_dir():return {'status':'MISSING','root':str(root)}
    aliases={'train':'train','val':'validation','valid':'validation','validation':'validation','test':'test'}
    target=unique(expected,lambda r:(r['split'],Path(r['file']).stem)); found=[]; problems=[];seen=set()
    try:
        names=yaml.safe_load((root/'data.yaml').read_text())['names']
    except (OSError,KeyError,TypeError,yaml.YAMLError) as e:return {'status':'REVIEW','root':str(root),'error':str(e)}
    for sd in sorted(root.iterdir()):
        if sd.name not in aliases or not (sd/'images').is_dir():continue
        sp=aliases[sd.name]
        if sp in seen:problems.append('Duplicate split alias: '+str(sd))
        seen.add(sp)
        for f in sorted((sd/'images').iterdir()):
            if not f.is_file() or f.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
            k=(sp,f.stem);x=target.get(k)
            if x is None:problems.append('Unmatched detector image: '+str(f));continue
            q={'rel':x['rel'],'source':x['source'],'id':x['id'],'split':sp,'content':x['sha256'],'level':x['level'],'detector_image_sha256':sha(f)}
            try:
                lp=sd/'labels'/(f.stem+'.txt'); q['label_sha256']=sha(lp); boxes=[]
                for line in lp.read_text().splitlines():
                    if not line.strip():continue
                    vals=line.split();need(len(vals)==5,'Non-box annotation'); c=int(vals[0]);xy=list(map(float,vals[1:]));need(all(math.isfinite(v) and 0<=v<=1 for v in xy) and xy[2]>0 and xy[3]>0,'Invalid coordinates'); name=names[c] if isinstance(names,list) else names.get(c,names.get(str(c)));need(str(name) in LEVEL_MAP,'Unmapped detector class');boxes.append([LEVEL_MAP[str(name)],*xy])
                need(boxes,'Empty detector label');q['mapped_boxes']=sorted(boxes);q['all_classes_match_classifier']=all(b[0]==x['level'] for b in boxes)
            except (OSError,ValueError,RuntimeError,IndexError,KeyError,TypeError) as e:q['annotation_issue']=str(e)
            found.append(q)
    by=groups(found,lambda r:(r['split'],Path(r['rel']).stem));missing=sorted(set(target)-set(by));duplicate=[k for k,v in by.items() if len(v)>1]
    by_content=groups(found,lambda r:r['content']); dg=[v for v in by_content.values() if len(v)>1]; ann=lambda v: all('mapped_boxes' in r for r in v) and all(r['mapped_boxes']==v[0]['mapped_boxes'] for r in v)
    return {'status':'COMPLETE' if not(problems or missing or duplicate or any('annotation_issue' in r for r in found)) else 'REVIEW','root':str(root),'n_matched':len(found),'n_expected':len(expected),'byte_matches_classifier':sum(r['detector_image_sha256']==r['content'] for r in found),'annotation_issues':sum('annotation_issue' in r for r in found),'class_disagreements':sum(r.get('all_classes_match_classifier') is False for r in found),'duplicate_content_groups':len(dg),'groups_with_equal_mapped_annotations':sum(ann(v) for v in dg),'missing':missing,'duplicate_keys':duplicate,'problems':problems,'records':found}

def detector_comparison(five,seven):
    if 'records' not in five or 'records' not in seven:return {'status':'MISSING_INPUT'}
    A=groups(five['records'],identity);B=groups(seven['records'],identity); common=set(A)&set(B); pairs=[]
    for k in sorted(common):
        if len(A[k])!=1 or len(B[k])!=1:continue
        x,y=A[k][0],B[k][0];pairs.append({'source':k[0],'id':k[1],'split_equal':x['split']==y['split'],'image_bytes_equal':x['detector_image_sha256']==y['detector_image_sha256'],'mapped_annotations_equal':x['mapped_boxes']==y['mapped_boxes'] if 'mapped_boxes' in x and 'mapped_boxes' in y else None})
    return {'status':'COMPLETE' if len(pairs)==902 and five['status']==seven['status']=='COMPLETE' else 'REVIEW','matched':len(pairs),'split_matches':sum(r['split_equal'] for r in pairs),'image_byte_matches':sum(r['image_bytes_equal'] for r in pairs),'mapped_annotation_matches':sum(r['mapped_annotations_equal'] is True for r in pairs),'mapped_annotation_differences':sum(r['mapped_annotations_equal'] is False for r in pairs),'mapped_annotation_unavailable':sum(r['mapped_annotations_equal'] is None for r in pairs),'pairs':pairs}

def hash_analysis(b,inventory):
    s=json.loads(b['summary.json']);need(s['status']=='PASS' and s['approved_14a_sha256']==INV_SHA,'14B gate failed')
    need(digest(b['nearest_neighbours.jsonl'])==s['nearest_neighbours_sha256'],'14B record hash mismatch')
    rr=jsonl(b['nearest_neighbours.jsonl']);need(len(rr)==1158,'Unexpected hash row count');out={}; joins={}
    for rep in ('whole','crops'):
        for panel in ('five','seven'):
            iv=inventory['analyses'][rep][panel+'_inventory']; lookup=unique(iv,identity); held={k for k,r in lookup.items() if r['split']!='train'}
            rows=[r for r in rr if r['representation']==rep and r['panel']==panel]; idx=unique(rows,identity);need(set(idx)==held,'Hash cohort mismatch')
            obs=[]
            for r in rows:
                x=lookup[identity(r)];n=lookup[(r['nearest_source'],r['nearest_id'])];need(n['split']=='train' and r['nearest_level']==n['level'] and r['level']==x['level'] and r['split']==x['split'] and r['rel']==x['rel'],'Hash join mismatch')
                need(r['same_level']==(n['level']==x['level']),'Hash correctness mismatch')
                obs.append(dict(r,content=x['sha256'],correct=r['same_level'],pred=r['nearest_level']))
                if panel=='seven':joins[(rep,x['rel'])]=r
            out[f'{rep}_{panel}']={sp:cohort([r for r in obs if r['split']==sp]) for sp in ('validation','test')}
    return out,joins

def rank(vals):
    out=[0.0]*len(vals); order=sorted(range(len(vals)),key=lambda i:vals[i]); i=0
    while i<len(vals):
        j=i+1
        while j<len(vals) and vals[order[j]]==vals[order[i]]:j+=1
        for k in order[i:j]:out[k]=(i+j+1)/2
        i=j
    return out
def rho(x,y):
    if len(x)<3 or len(set(x))<2 or len(set(y))<2:return None
    return S.correlation(rank(x),rank(y))
def bridge(rows):
    # rows are one target per condition. Collapse to equal original content groups,
    # not composite rows. Source-specific summaries are descriptive and overlapping.
    def calc(rs):
        by=groups(rs,lambda r:r['content']); v=[{'whole_bits':mean(x['whole_bits'] for x in a),'crop_bits':mean(x['crop_bits'] for x in a),'delta':mean(x['delta'] for x in a),'clean':mean(x['clean'] for x in a),'perturbed':mean(x['perturbed'] for x in a)} for a in by.values()]
        return {'n_targets':len(rs),'n_content_groups':len(v),'mean_delta':mean(x['delta'] for x in v),'spearman_whole_bits_vs_delta':rho([x['whole_bits'] for x in v],[x['delta'] for x in v]),'spearman_crop_bits_vs_delta':rho([x['crop_bits'] for x in v],[x['delta'] for x in v]),'mean_clean':mean(x['clean'] for x in v),'mean_perturbed':mean(x['perturbed'] for x in v)}
    # Bin at group level so one content cannot be in both pooled strata.
    by=groups(rows,lambda r:r['content']); near={h for h,v in by.items() if mean(x['whole_bits'] for x in v)<=10}
    return {'all':calc(rows),'within10':[calc([r for r in rows if r['content'] in near]),calc([r for r in rows if r['content'] not in near])], 'within10_order':['<=10 mean group bits','>10 mean group bits'], 'by_nominal_source':{s:calc(v) for s,v in groups(rows,lambda r:r['source']).items()}}
def bridge_row(x,h,clean,perturbed,condition,model):
    return {'rel':x['rel'],'content':x['sha256'],'source':x['source'],'level':x['level'],'condition':condition,'model':model,'whole_bits':h['whole',x['rel']]['bits'],'crop_bits':h['crops',x['rel']]['bits'],'clean':clean,'perturbed':perturbed,'delta':perturbed-clean}

def laser_analysis(b,idx,h):
    p=json.loads(b['evaluation/PASS.json']);m=json.loads(b['prepare_manifest.json']);need(p['status']=='PASS' and digest(b['prepare_manifest.json'])=='ffaa5e1de829664d66e1239d42105aacef0e13c34eb079b40bdd6f077b2d6c94','Laser gate failed')
    for k,v in p['artifact_sha256'].items():need(digest(b['evaluation/'+k])==v,'Laser artifact mismatch')
    prep=unique(m['records'],lambda r:r['id']);rows=jsonl(b['evaluation/predictions.jsonl']);need(len(rows)==424,'Laser row count'); out=[]
    for r in rows:
        x=idx[r['relative_path']];a=prep[r['id']];need(x['split']=='test' and x['level']==r['true_class']==a['true_class'] and x['sha256']==a['original_sha256'] and a['relative_path']==x['rel'] and r['source']==x['source'],'Laser join mismatch')
        need(r['correct']==(r['pred_class']==x['level']),'Laser correctness mismatch');out.append(dict(r,rel=x['rel'],content=x['sha256'],level=x['level'],pred=r['pred_class']))
    by=unique(out,lambda r:(r['rel'],r['condition']));test=[x for x in idx.values() if x['split']=='test'];need(set(by)=={(x['rel'],c) for x in test for c in CONDS},'Laser incomplete cohort')
    br=[];summary={}
    for c in CONDS:
        summary[c]=cohort([r for r in out if r['condition']==c]);
        if c=='original':continue
        rr=[bridge_row(x,h,int(by[x['rel'],'original']['correct']),int(by[x['rel'],c]['correct']),c,'MambaVision-S RGB') for x in test];br+=rr;summary[c]['bridge']=bridge(rr)
    return summary,br

def phase8c_analysis(b,idx,h):
    stems=unique([x for x in idx.values() if x['split']=='validation'],lambda r:Path(r['file']).stem);source_sets={k:{r['source'] for r in v} for k,v in groups(list(stems.values()),lambda r:r['sha256']).items()};out={}; bridges=[]; observations=[]; ref=None
    for model in MODELS:
        prefix='full/'+model+'/';p=json.loads(b[prefix+'PASS.json']);rows=jsonl(b[prefix+'predictions.jsonl']);need(p['status']=='PASS' and p['n_rows']==len(rows)==1963 and digest(b[prefix+'predictions.jsonl'])==p['predictions_sha256'],'Phase8C gate failed '+model)
        need(len(unique(rows,lambda r:r['composite_id']))==1963,'Phase8C duplicate observations'); mapped=[]
        for r in rows:
            x=stems[r['target_id']];need(x['level']==r['gt_class']==r['target_class'] and x['source']==r['target_source'],'Phase8C target join mismatch')
            d=stems[r['donor_id']] if r['donor_id'] is not None else None
            if d:need(d['level']==r['donor_class'] and d['source']==r['donor_source'],'Phase8C donor join mismatch')
            c=r['condition'];pred=r['pred_class'] if model=='classifier' else r['matched_pred_class']; ok=r['correct'] if model=='classifier' else r['endtoend_correct'];need(ok==(pred==x['level'] and (model=='classifier' or r['localized_iou50'])),'Phase8C correctness mismatch')
            mapped.append({'composite_id':r['composite_id'],'condition':c,'rel':x['rel'],'content':x['sha256'],'source':x['source'],'level':x['level'],'pred':pred,'correct':ok,'localized':r.get('localized_iou50'),'conditional_correct':r.get('conditional_correct'),'donor_content':d['sha256'] if d else None,'donor_source':d['source'] if d else None,'donor_level':d['level'] if d else None,'donor_rel':d['rel'] if d else None,'composite_sha256':r['image_sha256'],'label_sha256':r['label_sha256'],'model':model})
        obs=sorted((r['composite_id'],r['rel'],r['donor_rel'],r['composite_sha256'],r['label_sha256']) for r in mapped)
        if ref is None:ref=obs
        else:need(ref==obs,'Different model observation sets')
        clean=unique([r for r in mapped if r['condition']=='clean'],lambda r:r['rel']);need(len(clean)==203,'Missing clean targets'); report={}
        for c,expected in [('clean',203),('A',542),('B',609),('C',609)]:
            rs=[r for r in mapped if r['condition']==c];need(len(rs)==expected,'Phase8C condition count mismatch'); target=groups(rs,lambda r:r['rel']);
            # Equal target -> equal raw content, keeping all distinct interventions.
            tr=[dict(rel=k,content=v[0]['content'],correct=mean(x['correct'] for x in v),source=v[0]['source'],level=v[0]['level']) for k,v in target.items()]
            report[c]={'pooled_accuracy_or_endtoend':mean(r['correct'] for r in rs),'target_weighted_then_content_weighted':cohort(tr),'n_observations':len(rs),'n_unique_composite_bytes':len({r['composite_sha256'] for r in rs}),'n_unique_target_donor_content_pairs':len({(r['content'],r['donor_content']) for r in rs}),'same_content_as_target':sum(r['content']==r['donor_content'] for r in rs),'target_donor_content_source_sets_overlap':sum(bool(source_sets[r['content']] & source_sets[r['donor_content']]) for r in rs if r['donor_content'] is not None),'n_unique_donor_contents':len({r['donor_content'] for r in rs if r['donor_content'] is not None}),'duplicate_donor_content_within_target_excess':sum(len(v)-len({r['donor_content'] for r in v}) for v in target.values())}
            if model!='classifier':
                loc=[r for r in rs if r['localized']];report[c].update(localization_rate=mean(r['localized'] for r in rs),conditional_classification_accuracy=mean(r['conditional_correct'] for r in loc),content_weighted_localization=mean(mean(mean(r['localized'] for r in target[k]) for k in ks) for ks in groups(list(target),lambda k:idx[k]['sha256']).values()))
            if c in ('B','C'):
                wrong=[r for r in rs if r['pred'] is not None and not r['correct'] and (model=='classifier' or r['localized'])];report[c]['donor_attraction_among_localized_wrong_or_classifier_wrong']=mean(r['pred']==r['donor_level'] for r in wrong)
            if c!='clean':
                br=[bridge_row(idx[k],h,int(clean[k]['correct']),mean(r['correct'] for r in v),c,model) for k,v in target.items()];bridges+=br;report[c]['bridge']=bridge(br)
                # A availability differs; matched-target clean contrast is used.
                report[c]['matched_clean_delta']=mean(r['delta'] for r in br)
        out[model]=report;observations+=mapped
    return out,bridges,observations

def heldout_analysis(d,idx):
    need(d['inventory_sha256_paths_and_labels']=='662b802f8508ff4d02e9a921968720cc999aa03e12b51614066aee894d8e16da','Heldout inventory mismatch'); report={}
    for src,run in d['runs'].items():
        rs=run['heldout_predictions'];need(set(unique(rs,lambda r:r['path']))=={x['rel'] for x in idx.values() if x['source']==src},'Heldout cohort mismatch'); train={x['sha256'] for x in idx.values() if x['source']!=src and x['split']=='train'}; val={x['sha256'] for x in idx.values() if x['source']!=src and x['split']=='validation'}; obs=[]
        for r in rs:
            x=idx[r['path']];need(x['level']==r['true_label'] and x['source']==src and x['split']==r['split'],'Heldout label mismatch');obs.append(dict(x,content=x['sha256'],pred=r['numeric_prediction'],correct=r['numeric_prediction']==x['level'],train_exposed=x['sha256'] in train,val_exposed=x['sha256'] in val))
        report[src]={'all':metrics(obs),'identical_training_counterpart':metrics([r for r in obs if r['train_exposed']]),'no_identical_training_counterpart':metrics([r for r in obs if not r['train_exposed']]),'identical_validation_counterpart':metrics([r for r in obs if r['val_exposed']]),'neither_training_nor_validation_counterpart':metrics([r for r in obs if not r['train_exposed'] and not r['val_exposed']])}
    return report

def feasibility(inv):
    out={}
    for excluded in [{'v4'},{'v4-UV'},{'v4','v4-UV'},{'v4','v4-UV','v4-IR'},{'September'}]:
        hold=[x for x in inv if x['source'] in excluded]; hh={x['sha256'] for x in hold}; rest=[x for x in inv if x['source'] not in excluded and x['split'] in ('train','validation')]; clean=[x for x in rest if x['sha256'] not in hh]
        rows=[{'level':i,'train_files':sum(x['level']==i and x['split']=='train' for x in clean),'train_unique':len({x['sha256'] for x in clean if x['level']==i and x['split']=='train'}),'val_unique':len({x['sha256'] for x in clean if x['level']==i and x['split']=='validation'}),'holdout_unique':len({x['sha256'] for x in hold if x['level']==i})} for i in range(11)]
        out['+'.join(sorted(excluded))]={'excluded_sources':sorted(excluded),'purged_identical_train_val_files':len(rest)-len(clean),'remaining_train_unique':len({x['sha256'] for x in clean if x['split']=='train'}),'remaining_validation_unique':len({x['sha256'] for x in clean if x['split']=='validation'}),'heldout_unique':len(hh),'per_class':rows,'min3_unique_train_and_at_least1_val_feasible':all(r['train_unique']>=3 and r['val_unique']>=1 for r in rows)}
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--evidence',type=Path,default=Path('results/evidence_exports'));ap.add_argument('--out',type=Path,default=Path('results/reconciliation/integrated_v1'));ap.add_argument('--raw',type=Path,default=Path('/data/Grace/soil-moisture-dataset'));ap.add_argument('--heldout',type=Path);a=ap.parse_args();out=a.out.resolve();need(not out.exists(),'Output exists; use a new --out'); root=a.evidence.resolve()
    b=load_bundle(root,'five_seven_reconciliation_v1.tar.gz',['reconciliation.json']);need(digest(b['reconciliation.json'])==INV_SHA,'14A manifest mismatch');d=json.loads(b['reconciliation.json']);need(d['status']=='PASS','14A gate failed');inv=d['analyses']['whole']['seven_inventory'];idx=unique(inv,lambda r:r['rel']);ci=unique(d['analyses']['crops']['seven_inventory'],identity);need(len(idx)==1026 and len(ci)==1026,'Inventory count mismatch')
    master=Path(d['input_paths']['whole'][1]); crops=Path(d['input_paths']['crops'][1]);
    for p in [a.raw,master,crops,root,*[Path(p) for v in d['input_paths'].values() for p in v]]:need(p.resolve()!=out and p.resolve() not in out.parents,'Output inside input tree')
    out.mkdir(parents=True,exist_ok=False); report={'status':'INCOMPLETE','script_sha256':sha(__file__),'approved_archives':APPROVED,'approved_14a_sha256':INV_SHA,'limitations':['Original-content grouping is not physical-sample grouping.','Association is descriptive; source, class, crop geometry and donor reuse confound interpretation. No significance tests.','No AP recomputation or retraining; Phase8C detector end-to-end and localization metrics only.','Phase8C group weighting uses original whole-image SHA, not sanitized/composite equivalence. Average target rates within content; does not discard distinct perturbations.','Historical five-source ViT aggregate accuracy is not newly reproduced; no invented per-image predictions.','Hash similarities use original images, not sanitized Phase8C inputs.','MAE for detector target-weighted entries is not calculated.','Detector label audit compares normalized class/box tuples exactly (no coordinate tolerance); differences can reflect formatting precision, preprocessing or annotation changes.','The raw-source gate verifies the 1,026 included images, not excluded or unlabeled export files.','The common-cohort analysis is limited to available archived predictions; current detector inventory does not establish historical detector evaluation identity.']}
    try:
        print('A: raw-source verification',flush=True);rawrows,issues=raw_gate(inv,a.raw,master,crops,ci);dump(out/'raw_verification.json',{'records':rawrows,'issues':issues});report['raw_verification']={'n':len(rawrows),'byte_issues':issues,'annotation_issues':[r for r in rawrows if 'annotation_issue' in r or not r.get('first_label_matches_master',False)]};need(not issues,'Raw/master/crop byte verification failed; downstream analysis blocked')
        print('B: duplicate groups and annotations',flush=True);report['duplicates']=duplication(inv,rawrows);report['duplicate_aware_holdout_feasibility']=feasibility(inv)
        five_detector=detector_inventory(Path(d['input_paths']['whole'][0]).parent/'Master_YOLO',d['analyses']['whole']['five_inventory']);seven_detector=detector_inventory(master.parent/'Master_Detection',inv);report['detector_inventory_audit']={'five':five_detector,'seven':seven_detector,'common':detector_comparison(five_detector,seven_detector)}
        need(report['duplicates']['cross_split_groups']==0 and report['duplicates']['mixed_level_groups']==0,'Unexpected cross-split or mixed-class exact group')
        print('C: perceptual-hash common cohorts',flush=True);h=load_bundle(root,'perceptual_hash_v1_evidence.tar.gz',['nearest_neighbours.jsonl','summary.json']);report['hash_common_cohorts'],joins=hash_analysis(h,d)
        print('D: laser removal and common cohorts',flush=True);l=load_bundle(root,'laser_removal_v2_evaluation.tar.gz',['prepare_manifest.json','evaluation/PASS.json','evaluation/summary.json','evaluation/predictions.jsonl']);report['laser'],br=laser_analysis(l,idx,joins)
        print('E: Phase8C duplicate-aware contextual analysis',flush=True);p=load_bundle(root,'phase8c_v2_1_full_evidence.tar.gz',[f'full/{m}/{f}' for m in MODELS for f in ['PASS.json','predictions.jsonl']]);report['phase8c'],br2,obs=phase8c_analysis(p,idx,joins);dump(out/'phase8c_joined_observations.json',obs);dump(out/'bridging_target_rows.json',br+br2)
        print('F: heldout exposure and feasibility',flush=True);candidates=[a.heldout] if a.heldout else [root/HELD,Path.home()/'paper2_evidence_exports'/HELD,Path('results/phase8a')/HELD]; candidates=[p for p in candidates if p is not None and p.is_file()];matched=[p for p in candidates if sha(p)==HELD_SHA]
        if matched:report['heldout']=heldout_analysis(json.loads(matched[0].read_text()),idx);report['heldout_input_sha256']=HELD_SHA
        else:report['heldout']={'status':'MISSING_OR_HASH_MISMATCH','searched':[str(p) for p in candidates],'expected_sha256':HELD_SHA}
        report['common_cohort_availability']={'five_source_whole_ViT':'Historical aggregate 90/90 reported for both whole-image runs; not independently reproduced here.','seven_source_MambaVision_RGB':'Available from verified laser original predictions; see laser/original/common.','other_ViT_and_MambaVision_variants':'No filename-linked frozen predictions supplied; separate validated inference or retrieval needed.','five_source_crop_ViT':'Historical aggregate 84/90 and multiseed results; per-image records not supplied.','detector_AP':'Not recomputed; distinct task and denominator. See detector_inventory_audit for current annotation comparison, not proof of historical inference equivalence.'}
        report['status']='PASS_WITH_LIMITATIONS' if matched and not report['raw_verification']['annotation_issues'] and report['detector_inventory_audit']['common']['status']=='COMPLETE' else 'REVIEW_PARTIAL'
    except Exception as e:
        report['status']='BLOCKED';report['error']=str(e);dump(out/'integrated_report.json',report);raise
    dump(out/'integrated_report.json',report)
    summary={'status':report['status'],'raw_n':len(rawrows),'raw_byte_issues':len(issues),'annotation_issues':len(report['raw_verification']['annotation_issues']),'duplicate_groups':report['duplicates']['duplicate_groups'],'unique_contents':report['duplicates']['unique_contents'],'mapped_annotation_group_counts':report['duplicates']['annotation_group_counts'],'laser_original':report['laser']['original'],'laser_reconstructed':report['laser']['reconstructed'],'heldout_status':report['heldout'].get('status','COMPLETE'),'detector_common_status':report['detector_inventory_audit']['common']['status'],'limitations':report['limitations'],'artifact_sha256':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    dump(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True);print('INTEGRATED RECONCILIATION',report['status'],'; evidence:',out,flush=True)
    return 0 if report['status']=='PASS_WITH_LIMITATIONS' else 2
if __name__=='__main__':sys.exit(main())
