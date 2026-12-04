#!/usr/bin/env python3
"""Phase 8C locked evaluation, revision 2.1. Read-only inputs; new versioned outputs.
Run from repository, one model/environment at a time. Pilot before full run.
No training, repair, composite generation, exclusions, CIs or noise subtraction.
"""
import argparse, collections, hashlib, json, math, os, re, sys, tempfile, time
from pathlib import Path

VERSION = 'phase8c-v2.1'
MODELS = ('classifier','yolo_pretrained','yolo_scratch','mamba_yolo')
REPO = Path(__file__).resolve().parent
VAL = Path('/data/Grace/Master_Detection_overlay_sanitized/val')
CLASS_TRAIN = Path('/data/Grace/Master_Soil_Moisture/train')
MV_REPO = Path('/data/Grace/MambaVision')
MY_REPO = Path('/data/Grace/Mamba-YOLO')
AUDIT = 'phase8c_independent_audit_20261204T184247606586Z.json'
MANIFEST_HASH = 'f21b115e9009e5e052b510ef5b26e1d71121791d5237ba7543ec3ca47be83242'
EXPECTED_COUNTS = {'A':542,'B':609,'C':609}
EXPECTED_TARGETS = {'A':199,'B':203,'C':203}
SOURCE_MODALITY = {'v4':'UV','v4-UV':'UV','September':'UV','v4-IR':'Near-IR','IR':'Near-IR','5sagf':'Near-IR','Stir-Sept':'Mixed-UV-Red'}
# Operational generator labels, NOT independently verified illumination metadata.
PREFIXES = [('Soil-Moisture-v4-IR-','v4-IR'),('Soil-Moisture-v4-UV-','v4-UV'),('Soil-Moisture-v4-','v4'),('Soil-Moisture-IR-','IR'),('Soil-Moisture-1_','5sagf'),('Soil_Moisture_September-','September'),('Soil_Moisture_Stir_September-','Stir-Sept')]
RUN_NAMES = {'yolo_pretrained':'yolov8s_8B1_pretrained_v2','yolo_scratch':'yolov8s_8B1_pretrained','mamba_yolo':'mambayolo_t_8B3_scratch'}
PRED_ARGS = dict(conf=.001,iou=.7,max_det=300,imgsz=640,half=False,verbose=False,device=0,augment=False,agnostic_nms=False)
VAL_ARGS = dict(conf=.001,iou=.7,max_det=300,imgsz=640,half=False,device=0,batch=16,rect=True,workers=0,plots=False,save_json=False,save_txt=False,augment=False,agnostic_nms=False,split='val')
EXTS = {'.png','.jpg','.jpeg'}


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()


def atomic_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False,encoding='utf-8') as f:
        tmp=Path(f.name); json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def atomic_jsonl(path,rows):
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False,encoding='utf-8') as f:
        tmp=Path(f.name)
        for row in rows:f.write(canonical(row)+'\n')
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def source(name):
    for p,s in PREFIXES:
        if name.startswith(p):return s
    raise RuntimeError(f'Unknown acquisition source: {name}')


def checkpoint(repo,model):
    return repo/'results/mambavision_fullimage_best_model.pth' if model=='classifier' else MY_REPO/'output_dir/soil_moisture'/RUN_NAMES[model]/'weights/best.pt'


def image_index(val):
    import cv2
    idx={}
    for p in sorted((val/'images').iterdir()):
        if p.suffix.lower() not in EXTS:continue
        tid=p.stem; require(tid not in idx,f'Duplicate stem: {tid}')
        lp=val/'labels'/f'{tid}.txt'; require(lp.is_file(),f'Missing label: {lp}')
        lines=[s.split() for s in lp.read_text().splitlines() if s.strip()]
        require(len(lines)==1 and len(lines[0])==5,f'Expected one YOLO box: {lp}')
        cls,cx,cy,w,h=map(float,lines[0]); require(all(math.isfinite(x) for x in (cls,cx,cy,w,h)),f'Nonfinite annotation: {lp}')
        require(cls==int(cls) and 0<=cls<=10 and 0<w<=1 and 0<h<=1 and 0<=cx<=1 and 0<=cy<=1,f'Invalid annotation: {lp}')
        im=cv2.imread(str(p)); require(im is not None,f'Unreadable image: {p}'); H,W=im.shape[:2]
        box=[max(0,int((cx-w/2)*W)),max(0,int((cy-h/2)*H)),min(W,int((cx+w/2)*W)),min(H,int((cy+h/2)*H))]
        require(0<=box[0]<box[2]<=W and 0<=box[1]<box[3]<=H,f'Invalid ROI: {p}')
        idx[tid]=dict(path=p,source=source(p.name),cls=int(cls),bbox=box,shape=[H,W],label=' '.join(lines[0]),label_sha=sha(lp),image_sha=sha(p))
    require(len(idx)==203,f'Expected 203 clean targets; got {len(idx)}')
    return idx


def eligible(t,d,c):
    if t is d:return False
    ss=t['source']==d['source'];sc=t['cls']==d['cls']
    return (ss and sc) if c=='A' else (ss and not sc) if c=='B' else (not ss and not sc)


def build_dataset(repo,val,audit_path):
    import cv2
    import numpy as np
    mf=repo/'results/phase8c/full/composite_metadata.json'; mh=sha(mf)
    require(mh==MANIFEST_HASH,'Frozen manifest SHA-256 mismatch; STOP, investigate before evaluating.')
    audit=json.loads(audit_path.read_text()); require(audit['manifest_sha256']==mh and audit['status']=='PASS' and audit['pixel_exact_pass']==1760 and audit['issue_count']==0 and audit['indexed_targets']==203,'Independent audit report does not match locked corpus')
    require(Path(audit['sanitized_val']).resolve()==val.resolve(),'Audit sanitized root mismatch')
    idx=image_index(val); records=json.loads(mf.read_text()); require(len(records)==1760,'Manifest count !=1760')
    groups=collections.defaultdict(list); seen=set(); paths=set(); observations={}; cache={}
    for tid,t in idx.items():
        cid='clean__'+tid
        observations[cid]=dict(composite_id=cid,target_id=tid,target_class=t['cls'],target_source=t['source'],target_modality=SOURCE_MODALITY[t['source']],condition='clean',donor_id=None,donor_class=None,donor_source=None,donor_modality=None,donor_rep=None,same_modality=None,**{k:None for k in ('repair_tier','repair_method','repair_candidate_count','repair_candidate_support','weak_candidate_support','repair_selected_score','repair_shrink_fraction_used')},image_path=str(t['path']),image_sha256=t['image_sha'],gt_bbox=t['bbox'],gt_class=t['cls'],yolo_label=t['label'],label_sha256=t['label_sha'],image_shape=t['shape'])
    for r in records:
        cid,tid,did,c=(r[k] for k in ('composite_id','target_id','donor_id','condition'))
        require(cid not in seen and tid in idx and did in idx and c in 'ABC' and len(c)==1,f'Invalid identity: {cid}');seen.add(cid)
        t,d=idx[tid],idx[did]; require(eligible(t,d,c),f'Eligibility failure: {cid}')
        require((r['target_source'],r['target_class'],r['donor_source'],r['donor_class'])==(t['source'],t['cls'],d['source'],d['cls']),f'Metadata class/source mismatch: {cid}')
        require(r['target_bbox']==t['bbox'] and r['roi_integrity_ok'] is True and r['repair_admissible'] is True and r['repair_tier'] in (1,2),f'ROI/repair failure: {cid}')
        rep=r['donor_index'];require(type(rep) is int and 0<=rep<3 and re.fullmatch(r't\d+_'+c+'_'+str(rep),cid),f'Donor index/id mismatch: {cid}')
        tm,dm=SOURCE_MODALITY[t['source']],SOURCE_MODALITY[d['source']]
        require(r['same_modality']==((tm==dm) if c=='C' else None),f'Modality flag mismatch: {cid}')
        p=(repo/Path(r['composite_path'])).resolve();require(p.parent==mf.parent.resolve() and p.name==cid+'.png' and p.is_file() and p not in paths,f'Composite path mismatch: {cid}');paths.add(p)
        im=cv2.imread(str(p)); require(im is not None and list(im.shape[:2])==t['shape'],f'Bad composite: {cid}')
        x1,y1,x2,y2=t['bbox']
        if tid not in cache:
            orig=cv2.imread(str(t['path']));cache[tid]=orig[y1:y2,x1:x2].copy()
        require(np.array_equal(im[y1:y2,x1:x2],cache[tid]),f'Current ROI bytes differ: {cid}')
        # Copy ALL original generator metadata; preserve nulls and distinguish derived fields.
        row=dict(r);row.update(donor_rep=rep,target_modality=tm,donor_modality=dm,image_path=str(p),image_sha256=sha(p),gt_class=t['cls'],gt_bbox=t['bbox'],yolo_label=t['label'],label_sha256=t['label_sha'],image_shape=t['shape'])
        observations[cid]=row;groups[(tid,c)].append(row)
    for tid,t in idx.items():
        for c in 'ABC':
            n=sum(eligible(t,d,c) for d in idx.values()); rs=groups[(tid,c)]; k=min(3,n)
            require(len(rs)==k and len({r['donor_id'] for r in rs})==k and {r['donor_rep'] for r in rs}==set(range(k)),f'Donor coverage mismatch {tid}/{c}')
            require(all(r['donor_count_eligible']==n and r['donor_count_used']==k for r in rs),f'Donor metadata counts mismatch {tid}/{c}')
    require(dict(collections.Counter(r['condition'] for r in records))==EXPECTED_COUNTS,'Condition counts mismatch')
    require({c:sum(bool(groups[(t,c)]) for t in idx) for c in 'ABC'}==EXPECTED_TARGETS,'Eligible target counts mismatch')
    require(len(observations)==1963,'Full observation count mismatch')
    print('DATA PASS: 203 sanitized clean + 1760 composites; all ROI pixels and identities verified',flush=True)
    return observations,mh,sha(audit_path)


def pilot_ids(obs):
    # Deterministic all-donor groups for >=1 A-eligible target per source plus one weak-support target.
    targets={r['target_id'] for r in obs.values() if r['condition']=='A'}
    picks=set()
    for s in SOURCE_MODALITY:
        choices=sorted(t for t in targets if obs['clean__'+t]['target_source']==s)
        require(bool(choices),f'No A-eligible pilot target for {s}');picks.add(choices[0])
    weak=sorted(r['target_id'] for r in obs.values() if r.get('weak_candidate_support') and r['target_id'] in targets)
    require(bool(weak),'No weak-support candidate for pilot');picks.add(weak[0])
    return [cid for cid,r in obs.items() if r['target_id'] in picks]


def numeric_map():
    folders=sorted(p.name for p in CLASS_TRAIN.iterdir() if p.is_dir())
    require(set(folders)=={str(i) for i in range(11)} and len(folders)==11,'Classifier training folder mapping invalid')
    return {i:int(s) for i,s in enumerate(folders)}


def name_map(names):
    if isinstance(names,list):names=dict(enumerate(names))
    require(set(map(int,names))==set(range(11)),'Detector must have 11 class names')
    for k,v in names.items():require(str(v) in (str(k),f'Level_{k}'),f'Unexpected detector class map: {names}')
    return {int(k):str(v) for k,v in names.items()}


def env_and_model(repo,model):
    import torch
    require(torch.cuda.is_available(),'CUDA not available')
    expected='mambavision' if model=='classifier' else 'mambayolo'
    require(os.environ.get('CONDA_DEFAULT_ENV')==expected,f'Activate {expected} first')
    ck=checkpoint(repo,model);require(ck.is_file() and ck.stat().st_size>0,f'Checkpoint missing: {ck}')
    info=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),conda=expected,checkpoint=str(ck),checkpoint_sha256=sha(ck),python=sys.version)
    if model=='classifier':
        import torchvision
        from torchvision import transforms
        import torch.nn as nn
        torch.backends.cudnn.enabled=False;sys.path.insert(0,str(MV_REPO))
        from mambavision import models
        m=models.mamba_vision_S(pretrained=False);m.head=nn.Sequential(nn.Dropout(.3),nn.Linear(m.head.in_features,11));m.load_state_dict(torch.load(ck,map_location='cpu'),strict=True);m=m.to('cuda:0').float().eval()
        mp=numeric_map();tr=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]);info.update(mapping=mp,torchvision=torchvision.__version__,cudnn=False,model_source_sha256=sha(models.__file__))
        return m,(tr,mp),info
    sys.path.insert(0,str(MY_REPO))
    import ultralytics
    from ultralytics import YOLO
    import ultralytics.engine.validator as validator
    import ultralytics.models.yolo.detect.val as detect_val
    require(MY_REPO.resolve() in Path(ultralytics.__file__).resolve().parents,'Wrong Ultralytics package; expected local Mamba-YOLO fork')
    m=YOLO(str(ck));require(m.task=='detect','Checkpoint not a detector');names=name_map(m.names)
    info.update(ultralytics=ultralytics.__version__,ultralytics_path=ultralytics.__file__,validator_sha256=sha(validator.__file__),detection_validator_sha256=sha(detect_val.__file__),mapping=names)
    return m,None,info


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.


def match(dets,gt):
    ranked=[(iou(d['bbox'],gt),d['confidence'],-i,d) for i,d in enumerate(dets)]; best=max(ranked,key=lambda x:x[:3]) if ranked else None
    if best is None or best[0]<=0:return dict(matched_pred_class=None,matched_confidence=None,matched_bbox=None,matched_iou=0.,localized_iou50=False,localized_iou75=False,num_detections=len(dets))
    v,_,_,d=best;return dict(matched_pred_class=d['pred_class'],matched_confidence=d['confidence'],matched_bbox=d['bbox'],matched_iou=v,localized_iou50=v>=.5,localized_iou75=v>=.75,num_detections=len(dets))


def det_record(box,cls,conf):
    box=[float(x) for x in box];cls=int(cls);conf=float(conf)
    require(len(box)==4 and all(math.isfinite(x) for x in box) and box[2]>=box[0] and box[3]>=box[1] and 0<=cls<=10 and math.isfinite(conf) and 0<=conf<=1,'Invalid detector output')
    return dict(bbox=box,pred_class=cls,confidence=conf)


def infer(m,aux,model,row):
    import torch
    if model=='classifier':
        from PIL import Image
        tr,mp=aux
        with Image.open(row['image_path']) as im:x=tr(im.convert('RGB')).unsqueeze(0).to('cuda:0')
        with torch.inference_mode():logits=m(x)[0].float();p=torch.softmax(logits,0)
        require(logits.shape==(11,) and bool(torch.isfinite(logits).all()),'Invalid classifier logits')
        pred=mp[int(logits.argmax())];probs=[0.]*11;ls=[0.]*11
        for i,j in mp.items():probs[j]=float(p[i]);ls[j]=float(logits[i])
        out=dict(pred_class=pred,confidence=probs[pred],prob_vector=probs,logit_vector=ls,correct=pred==row['gt_class']);loc=True
    else:
        # Explicitly force the standalone predict protocol; AP is a separate validator pass.
        result=m.predict(source=row['image_path'],**PRED_ARGS)[0]; b=result.boxes
        require(getattr(m.predictor.model,'fp16',None) is False,'Predictor FP32 not verified')
        for k in ('conf','iou','max_det','half','augment','agnostic_nms'):
            require(getattr(m.predictor.args,k,None)==PRED_ARGS[k],f'Predictor setting mismatch: {k}')
        dets=[det_record(x,c,s) for x,c,s in zip(b.xyxy.cpu().tolist(),b.cls.cpu().tolist(),b.conf.cpu().tolist())]
        out=match(dets,row['gt_bbox']);loc=out['localized_iou50'];pred=out['matched_pred_class'];out.update(detections=dets,conditional_correct=(pred==row['gt_class']) if loc else None,endtoend_correct=bool(loc and pred==row['gt_class']))
    if row['condition'] in ('B','C'):
        out['donor_attracted_conditional']=(pred==row['donor_class']) if loc and pred!=row['gt_class'] else None
        out['donor_attracted_unconditional']=bool(loc and pred==row['donor_class'])
    return out


def rate(n,d):return dict(rate=n/d if d else None,n=n,of=d)
def delta(a,b):return a-b if a is not None and b is not None else None


def metrics(rows,clean,model):
    det=model!='classifier';out={'n_observations':len(rows),'n_targets':len({r['target_id'] for r in rows})}
    if det:
        for th in ('50','75'):
            k='localized_iou'+th;out['localization_iou'+th]=rate(sum(r[k] for r in rows),len(rows))
            if clean is not None:
                subset=[r for r in rows if clean[r['target_id']][k]];out['localization_retention_iou'+th]=rate(sum(r[k] for r in subset),len(subset))
        loc=[r for r in rows if r['localized_iou50']];out['conditional_accuracy']=rate(sum(r['conditional_correct'] is True for r in loc),len(loc));out['endtoend_accuracy']=rate(sum(r['endtoend_correct'] for r in rows),len(rows));out['mean_matched_iou']=sum(r['matched_iou'] for r in rows)/len(rows) if rows else None
    else:out['accuracy']=rate(sum(r['correct'] for r in rows),len(rows))
    da=[r for r in rows if r.get('donor_attracted_conditional') is not None]
    if rows and all(r['condition'] in ('B','C') for r in rows):out['donor_attraction_conditional']=rate(sum(r['donor_attracted_conditional'] for r in da),len(da));out['donor_attraction_unconditional']=rate(sum(r['donor_attracted_unconditional'] for r in rows),len(rows))
    return out


def equal_target_rate(rows,key,eligible=None):
    by=collections.defaultdict(list)
    for r in rows:
        if eligible is None or r['target_id'] in eligible:by[r['target_id']].append(r[key])
    values=[sum(v)/len(v) for v in by.values() if v]
    return dict(rate=sum(values)/len(values) if values else None,n_targets=len(values))


def summary(rows,model):
    clean={r['target_id']:r for r in rows if r['condition']=='clean'};by={c:[r for r in rows if r['condition']==c] for c in 'ABC'};key='correct' if model=='classifier' else 'endtoend_correct';out={'model':model,'clean':metrics(list(clean.values()),None,model),'conditions':{},'contrasts':{}}
    for c,rs in by.items():
        ts={r['target_id'] for r in rs};require(ts<=set(clean),f'Unmatched clean target: {c}')
        cs=[clean[t] for t in sorted(ts)];m=metrics(rs,clean,model);cm=metrics(cs,None,model)
        # Pooled clean replicated in exactly the same target multiplicities as condition rows.
        replicated=[clean[r['target_id']] for r in rs];crm=metrics(replicated,None,model)
        equal=equal_target_rate(rs,key);base=equal_target_rate(cs,key)
        d={k:delta(v['rate'],crm[k]['rate']) for k,v in m.items() if isinstance(v,dict) and 'rate' in v and isinstance(crm.get(k),dict) and 'rate' in crm[k]}
        if 'mean_matched_iou' in m:d['mean_matched_iou']=delta(m['mean_matched_iou'],crm['mean_matched_iou'])
        out['conditions'][c]=dict(pooled=m,matched_clean_unique=cm,matched_clean_replicate_weighted=crm,target_equal_primary=equal)
        out['contrasts']['delta_'+c]=dict(primary_target_equal=delta(equal['rate'],base['rate']),n_targets=len(ts),pooled_replicate_weighted=d)
    common={r['target_id'] for r in by['A']} & {r['target_id'] for r in by['B']};aa=equal_target_rate(by['A'],key,common);bb=equal_target_rate(by['B'],key,common)
    contrast=dict(n_targets=len(common),A=aa,B=bb,B_minus_A=delta(bb['rate'],aa['rate']))
    if model!='classifier':
        # For conditional accuracy, both conditions must have >=1 localized replicate at a target.
        A=[r for r in by['A'] if r['localized_iou50']];B=[r for r in by['B'] if r['localized_iou50']];both=common & {r['target_id'] for r in A} & {r['target_id'] for r in B};a=equal_target_rate(A,'conditional_correct',both);b=equal_target_rate(B,'conditional_correct',both);contrast['conditional_accuracy_common_localized_targets']=dict(A=a,B=b,B_minus_A=delta(b['rate'],a['rate']),n_targets=len(both))
        for th in ('50','75'):
            k='localized_iou'+th;eligible={t for t in common if clean[t][k]};a=equal_target_rate(by['A'],k,eligible);b=equal_target_rate(by['B'],k,eligible);contrast['retention_iou'+th]=dict(A=a,B=b,B_minus_A=delta(b['rate'],a['rate']),n_targets=len(eligible))
    out['contrasts']['B_minus_A_common_targets']=contrast
    return out


def validate_ap(repo,model_name,rs,condition,outdir):
    """Fresh Ultralytics val() on immutable labels, with actual validator detections.
    Raw predict() uses a separate single-image path; never assume its AP equals val().
    Capture is tested on cluster pilot before full inference.
    """
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils import ops
    import shutil
    captured={};effective={}
    with tempfile.TemporaryDirectory(prefix='phase8c_ap_') as tmp:
        base=Path(tmp);images=base/'images';labels=base/'labels';images.mkdir();labels.mkdir();lookup={}
        # Copies, not symlinks: Ultralytics image verification must never modify frozen files.
        for i,r in enumerate(rs):
            src=Path(r['image_path']);stem=f'{i:05d}';p=images/(stem+src.suffix.lower());shutil.copyfile(src,p);(labels/(stem+'.txt')).write_text(r['yolo_label']+'\n');lookup[stem]=r
        yaml=base/'data.yaml';yaml.write_text(f'path: {base}\ntrain: images\nval: images\nnc: 11\nnames: '+json.dumps([f'Level_{i}' for i in range(11)])+'\n')
        class CapturingValidator(DetectionValidator):
            def update_metrics(self,preds,batch):
                require(self.args.half is False,'Validator switched to FP16; inspect local validator.py patch')
                for k in ('conf','iou','max_det','imgsz','batch','rect','half','augment','agnostic_nms'):
                    effective[k]=getattr(self.args,k,None)
                # The native validator appends one statistics record per labeled image.
                old_stats=self.stats
                keys=('tp','conf','pred_cls','target_cls')
                before=len(old_stats['tp']) if isinstance(old_stats,dict) else len(old_stats)
                batch_ids=[]
                # Save all actual validator post-NMS boxes, mapped to original pixel coordinates.
                require(len(preds)==len(batch['im_file']),'Validator batch length mismatch')
                for i,pred in enumerate(preds):
                    stem=Path(batch['im_file'][i]).stem;require(stem in lookup,f'Unknown validator image: {stem}');r=lookup[stem];cid=r['composite_id'];require(cid not in captured,f'Duplicate validator image: {cid}')
                    p=pred.detach().clone();require(p.ndim==2 and p.shape[1]>=6,'Unexpected validator detection tensor')
                    if len(p):p[:,:4]=ops.scale_boxes(batch['img'][i].shape[1:],p[:,:4],batch['ori_shape'][i],ratio_pad=batch['ratio_pad'][i])
                    require(list(batch['ori_shape'][i])==r['image_shape'],f'Validator original shape mismatch: {cid}')
                    captured[cid]=dict(model_id=model_name,composite_id=cid,target_id=r['target_id'],condition=condition,gt_class=r['gt_class'],gt_bbox=r['gt_bbox'],yolo_label=r['yolo_label'],image_shape=r['image_shape'],validator_order=len(captured),detections=[det_record(x[:4],x[5],x[4]) for x in p.cpu().tolist()]);batch_ids.append(cid)
                result=super().update_metrics(preds,batch)
                st=self.stats
                require((len(st['tp']) if isinstance(st,dict) else len(st))-before==len(batch_ids),'Cannot align native AP stats with per-image detections')
                for i,cid in enumerate(batch_ids):
                    native={k:st[k][before+i] for k in keys} if isinstance(st,dict) else dict(zip(keys,st[before+i]))
                    row=captured[cid]; row['native_ap_stats']={k:v.detach().cpu().tolist() if hasattr(v,'detach') else v.tolist() for k,v in native.items()}
                    stats=row['native_ap_stats']; require(stats['target_cls']==[row['gt_class']] and len(stats['tp'])==len(stats['conf'])==len(stats['pred_cls'])==len(row['detections']),'Native AP stats do not align with annotations/detections')
                return result
        fresh=YOLO(str(checkpoint(repo,model_name)))
        m=fresh.val(validator=CapturingValidator,data=str(yaml),project=str(base/'runs'),name='val',**VAL_ARGS)
        require(set(captured)=={r['composite_id'] for r in rs},f'Validator did not process all {condition} images: {len(captured)}/{len(rs)}')
        for k in ('conf','iou','max_det','imgsz','half','rect','augment','agnostic_nms'):
            actual=effective[k];expected=VAL_ARGS[k]
            if k=='imgsz' and isinstance(actual,(tuple,list)):require(all(x==expected for x in actual),f'Validator setting mismatch {k}: {actual}')
            else:require(actual==expected,f'Validator setting mismatch {k}: {actual} != {expected}')
        result=dict(mAP50=float(m.box.map50),mAP50_95=float(m.box.map),precision=float(m.box.mp),recall=float(m.box.mr),n_images=len(rs),effective_settings=effective,source='Ultralytics val(), separately captured actual validator detections')
        require(all(math.isfinite(result[k]) and 0<=result[k]<=1 for k in ('mAP50','mAP50_95','precision','recall')),'Invalid AP metrics')
        reconstructed=ap_from_native(list(captured.values()))
        require(abs(reconstructed['mAP50']-result['mAP50'])<=1e-6 and abs(reconstructed['mAP50_95']-result['mAP50_95'])<=1e-6,'Native AP reconstruction does not match validator; inspect before proceeding')
        result['native_ap_reconstruction']=reconstructed
        atomic_jsonl(outdir/f'validator_{condition}_detections.jsonl',(captured[r['composite_id']] for r in rs));atomic_json(outdir/f'validator_{condition}_metrics.json',result)
        print(f'AP {condition}: n={len(rs)} mAP50={result["mAP50"]:.6f} mAP50-95={result["mAP50_95"]:.6f}',flush=True)
        del fresh
    torch.cuda.empty_cache()
    return result


def ap_from_native(rows):
    import numpy as np
    from ultralytics.utils.metrics import ap_per_class
    if not rows:return dict(mAP50=None,mAP50_95=None,n_images=0)
    rows=sorted(rows,key=lambda r:r['validator_order']);st=[r['native_ap_stats'] for r in rows]
    tp=np.concatenate([np.asarray(x['tp'],dtype=bool).reshape(-1,10) for x in st],axis=0)
    conf=np.concatenate([np.asarray(x['conf'],dtype=np.float32) for x in st]);pred=np.concatenate([np.asarray(x['pred_cls'],dtype=np.float32) for x in st]);true=np.concatenate([np.asarray(x['target_cls'],dtype=np.float32) for x in st])
    if not len(conf) or not tp.any():return dict(mAP50=0.,mAP50_95=0.,n_images=len(rows))
    # The cluster fork calls names.items() even when plot=False. Supply all class names.
    names={i:f'Level_{i}' for i in range(11)}
    out=ap_per_class(tp,conf,pred,true,plot=False,names=names);ap=out[5]
    return dict(mAP50=float(ap[:,0].mean()),mAP50_95=float(ap.mean()),n_images=len(rows))


def matched_ap_contrasts(outdir):
    raw={c:[json.loads(line) for line in (outdir/f'validator_{c}_detections.jsonl').read_text().splitlines()] for c in ('clean','A','B','C')}
    result={}
    for c in 'ABC':
        ts={r['target_id'] for r in raw[c]};clean=ap_from_native([r for r in raw['clean'] if r['target_id'] in ts]);pert=ap_from_native(raw[c]);result['delta_'+c]=dict(matched_clean=clean,perturbed=pert,n_targets=len(ts),**{k:delta(pert[k],clean[k]) for k in ('mAP50','mAP50_95')})
    ts={r['target_id'] for r in raw['A']} & {r['target_id'] for r in raw['B']};a=ap_from_native([r for r in raw['A'] if r['target_id'] in ts]);b=ap_from_native([r for r in raw['B'] if r['target_id'] in ts]);result['B_minus_A_common_targets']=dict(A=a,B=b,n_targets=len(ts),**{k:delta(b[k],a[k]) for k in ('mAP50','mAP50_95')})
    result['note']='AP contrasts use pooled confidence-ranked native validator stats on matched target subsets; unequal A/B donor multiplicities remain and AP contrasts are not equal-target weighted. No per-image AP averaging. Formal bootstrap remains Phase 8E.'
    return result


def verify_receipt(outdir,receipt):
    hashes=receipt['artifact_sha256']
    require(set(hashes)>={'run_manifest.json','summary.json','predictions.jsonl'},'Incomplete receipt artifact list')
    for name,h in hashes.items():
        require(Path(name).name==name and (outdir/name).is_file() and sha(outdir/name)==h,f'Completed artifact changed: {name}')


def read_completed(path,expected,model,fingerprint):
    rows={}
    if path.exists():
        with path.open() as f:
            for no,line in enumerate(f,1):
                try:r=json.loads(line)
                except Exception as e:raise RuntimeError(f'Invalid/partial JSONL line {no} in {path}; preserve file and investigate before resuming') from e
                cid=r['composite_id'];require(cid in expected and cid not in rows,f'Stale or duplicate observation: {cid}')
                require(r['model_id']==model and r['run_fingerprint']==fingerprint and r['observation_sha256']==digest(expected[cid]),f'Resume identity mismatch: {cid}')
                require(all(r.get(k)==v for k,v in expected[cid].items()),f'Resume metadata mismatch: {cid}')
                if model=='classifier':require(len(r['prob_vector'])==11 and len(r['logit_vector'])==11 and r['correct']==(r['pred_class']==r['gt_class']),'Invalid resumed classifier row')
                else:
                    rec=match(r['detections'],r['gt_bbox']);require(all(r[k]==v for k,v in rec.items()),f'Invalid resumed detector row: {cid}')
                rows[cid]=r
    return rows


def main(argv=None):
    import fcntl
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--stage',choices=['pilot','full'],required=True);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--sanitized-val',type=Path,default=VAL);p.add_argument('--audit-report',type=Path);a=p.parse_args(argv)
    repo=a.repo.resolve();val=a.sanitized_val.resolve();audit=(a.audit_report or repo/'results/evidence_exports'/AUDIT).resolve();model=a.model
    require(audit.is_file(),f'Independent audit missing: {audit}')
    obs,mh,ah=build_dataset(repo,val,audit);m,aux,env=env_and_model(repo,model)
    # Full data (including clean images + label bytes) fingerprint, even during pilot.
    inputs=dict(version=VERSION,script_sha256=sha(__file__),manifest_sha256=mh,independent_audit_sha256=ah,observations_sha256=digest(obs),model=model,environment=env,settings=dict(predict=PRED_ARGS,validator=VAL_ARGS,classifier='RGB PIL resize 224x224, ImageNet normalization, FP32, alphabetical-to-numeric output map'),modality_mapping=SOURCE_MODALITY,modality_note='Generator convention; physical illumination labels not independently verified',matching='Class-agnostic max IoU against integer frozen target ROI; ties by confidence then input order; zero overlap null match',ap_gt='Unrounded sanitized YOLO annotations, reused unchanged for every target composite')
    fingerprint=digest(inputs);root=repo/'results/phase8c/eval_v2_1';outdir=root/a.stage/model;outdir.mkdir(parents=True,exist_ok=True)
    lock=(outdir/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.stage=='full':
        receipt=root/'pilot'/model/'PASS.json';require(receipt.is_file(),'Pilot must pass first');rr=json.loads(receipt.read_text());require(rr['fingerprint']==fingerprint and rr['status']=='PASS','Pilot fingerprint changed; preserve previous pilot and investigate')
        verify_receipt(receipt.parent,rr)
    ids=pilot_ids(obs) if a.stage=='pilot' else list(obs);expected={cid:obs[cid] for cid in ids}
    state=dict(fingerprint=fingerprint,stage=a.stage,inputs=inputs,expected_rows=len(ids),expected_ids_sha256=digest(ids))
    cfg=outdir/'run_manifest.json'
    if cfg.exists():require(json.loads(cfg.read_text())==json.loads(canonical(state)),f'Run manifest mismatch in {outdir}; preserve old results, do not overwrite')
    else:
        require(not (outdir/'predictions.jsonl').exists(),'Existing rows without run manifest');atomic_json(cfg,state)
    raw=outdir/'predictions.jsonl';rows=read_completed(raw,expected,model,fingerprint)
    existing_receipt=outdir/'PASS.json'
    if existing_receipt.exists():
        prior=json.loads(existing_receipt.read_text());require(prior['fingerprint']==fingerprint and prior['n_rows']==len(expected)==len(rows) and sha(raw)==prior['predictions_sha256'] and sha(outdir/'summary.json')==prior['summary_sha256'],'Completed run artifacts changed; investigate, do not overwrite')
        verify_receipt(outdir,prior)
        print('Already completed with matching receipt; no outputs changed.');print(f'OUTPUT: {outdir}');return 0
    print(f'{a.stage.upper()} {model}: expected={len(expected)} already complete={len(rows)} fingerprint={fingerprint}',flush=True)
    t0=time.time()
    with raw.open('a',encoding='utf-8') as f:
        for cid,r in expected.items():
            if cid in rows:continue
            pred=infer(m,aux,model,r);row=dict(r,**pred,model_id=model,run_fingerprint=fingerprint,observation_sha256=digest(r));f.write(canonical(row)+'\n');f.flush();os.fsync(f.fileno());rows[cid]=row
            if len(rows)%100==0:print(f'{model}: {len(rows)}/{len(expected)}',flush=True)
    require(set(rows)==set(expected),'Incomplete output');ordered=[rows[cid] for cid in ids]
    # A separate companion detection file, derived atomically from the single authoritative journal.
    if model!='classifier':atomic_jsonl(outdir/'predict_detections.jsonl',({k:r[k] for k in ('model_id','composite_id','target_id','condition','gt_class','gt_bbox','yolo_label','image_shape','detections','run_fingerprint')} for r in ordered))
    result=summary(ordered,model);result.update(stage=a.stage,fingerprint=fingerprint,n_rows=len(ordered),metric_note='Pooled per-observation descriptive rates; matched-clean contrasts use replicate-weighting and equal-target primary accuracy/end-to-end accuracy. No donor rows removed. No statistical inference.')
    if model!='classifier':
        del m
        import torch
        torch.cuda.empty_cache()
        result['mAP']={c:validate_ap(repo,model,[r for r in ordered if r['condition']==c],c,outdir) for c in ('clean','A','B','C')}
        result['matched_AP_contrasts']=matched_ap_contrasts(outdir)
    # Historical baseline cross-check is reported, not used to tune or discard results.
    if a.stage=='full':
        if model=='classifier':result['baseline_reproduction']=dict(expected_correct=197,observed_correct=result['clean']['accuracy']['n'],match=result['clean']['accuracy']['n']==197)
        else:
            reference={'yolo_pretrained':.961945930522173,'yolo_scratch':.954725077536968,'mamba_yolo':.9593121420725602}[model];actual=result['mAP']['clean']['mAP50'];result['baseline_reproduction']=dict(historical_sanitized_mAP50=reference,observed_mAP50=actual,delta_pp=(actual-reference)*100,note='Check discrepancy before scientific interpretation; exact recovered sanitized FP32 reference.')
    atomic_json(outdir/'summary.json',result)
    # Verify all input bytes still match at end; no success receipt for changed data/checkpoint.
    require(sha(checkpoint(repo,model))==env['checkpoint_sha256'],'Checkpoint changed during run')
    require(sha(repo/'results/phase8c/full/composite_metadata.json')==mh,'Manifest changed during run')
    for r in obs.values():require(sha(r['image_path'])==r['image_sha256'],f'Image changed during run: {r["composite_id"]}')
    for r in obs.values():
        if r['condition']=='clean':require(sha(val/'labels'/(r['target_id']+'.txt'))==r['label_sha256'],f'Label changed: {r["target_id"]}')
    names=['run_manifest.json','summary.json','predictions.jsonl']
    if model!='classifier':names+=['predict_detections.jsonl']+[f'validator_{c}_{suffix}' for c in ('clean','A','B','C') for suffix in ('detections.jsonl','metrics.json')]
    receipt=dict(status='PASS',stage=a.stage,model=model,fingerprint=fingerprint,n_rows=len(ordered),summary_sha256=sha(outdir/'summary.json'),predictions_sha256=sha(raw),artifact_sha256={n:sha(outdir/n) for n in names},elapsed_seconds=time.time()-t0)
    atomic_json(outdir/'PASS.json',receipt);print(json.dumps(receipt,indent=2));print(f'OUTPUT: {outdir}',flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
