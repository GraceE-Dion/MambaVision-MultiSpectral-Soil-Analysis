#!/usr/bin/env python3
"""Supplementary Phase 8A laser-region removal. No training; no changes to inputs.
Prepare all 106 images and review repair-only evidence BEFORE inference. Uses the
recovered Phase 8C same-image texture search, with one explicit adaptation:
force full patch replacement inside the original annotated ROI (feathering is
retained outside it). Original, original-box black mask, matched padded black
mask, reconstructed image. Black-mask area control is not an additive correction.
V2: preserve the historical first-box black mask, but reconstruct the complete
annotated region for the one audited nested-box exception (t103). No label edits.
Usage: python 13r_laser_removal_reconstruction_v2.py --stage prepare
After independent visual QA: --stage evaluate --approved-manifest-sha256 HASH
"""
import argparse, collections, hashlib, importlib.util, json, math, os, re, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent
DATA = Path('/data/Grace/Master_Soil_Moisture')
LABELS = Path('/data/Grace/soil-moisture-dataset')
GEN = REPO/'13e_phase8c_generate_composites.py'
EVAL = REPO/'13q_phase8c_composite_evaluation_v2_1.py'
GEN_SHA = 'eb2f1c015f9fa37013fb7c6b80edc12450560daf7d90b052c3fb5b4ef556912c'
EVAL_SHA = 'eb701f2147b7a6f2b763ce6cf84a7b6423bc69dc4d01846b5541cd0d08aed64d'
CHECKPOINT_SHA = '305b74f42ba1183ebd326016800981365ec7b314b97488eddfdd6a986d436b71'
INVENTORY_SHA = '662b802f8508ff4d02e9a921968720cc999aa03e12b51614066aee894d8e16da'
CLASS_COUNTS = [8,12,15,9,16,8,10,6,7,6,9]
CONDITIONS = ('original','roi_black','padded_black','reconstructed')
EXTS = {'.jpg','.jpeg','.png'}
PREFIXES = [('Soil-Moisture-v4-IR-','v4-IR'),('Soil-Moisture-v4-UV-','v4-UV'),('Soil-Moisture-v4-','v4'),('Soil-Moisture-IR-','IR'),('Soil-Moisture-1_','5sagf'),('Soil_Moisture_September-','September'),('Soil_Moisture_Stir_September-','Stir-Sept')]


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(p,x):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)


def module(path,expected):
    require(path.is_file() and sha(path)==expected,f'Historical source mismatch: {path}; do not bypass hash check')
    spec=importlib.util.spec_from_file_location('laser_'+path.stem,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def source(name):
    for prefix,s in PREFIXES:
        if name.startswith(prefix):return s
    raise RuntimeError(f'Unrecognized source: {name}')


def inventory():
    allrows=[]
    for split in ('train','validation','test'):
        for label in range(11):
            d=DATA/split/str(label)
            if not d.is_dir():continue
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in EXTS:
                    require(p.is_file(),f'Not a file: {p}')
                    allrows.append((split,label,str(p.relative_to(DATA)),source(p.name)))
    digest=hashlib.sha256(json.dumps(allrows).encode()).hexdigest()
    require(len(allrows)==1026 and digest==INVENTORY_SHA,'Current original split inventory differs from verified Phase 8A.4 (paths/labels)')
    rows=[(label,rel,s) for split,label,rel,s in allrows if split=='test']
    require(len(rows)==106 and np.bincount([r[0] for r in rows],minlength=11).tolist()==CLASS_COUNTS,'Test cohort differs')
    return rows


def label_index():
    lookup=collections.defaultdict(list)
    for d in sorted(LABELS.iterdir()):
        if not d.is_dir():continue
        for split in ('train','valid','test'):
            p=d/split/'labels'
            if p.is_dir():
                for f in sorted(p.glob('*.txt')):lookup[f.stem].append(f)
    require(bool(lookup),'No source labels found')
    return lookup


def resolve_label(path,lookup):
    # Same ordered fallback convention as historical 12_/13_, but fail on ambiguity.
    stem=path.stem; candidates=[stem]
    parts=stem.split('_',1)
    if len(parts)>1:candidates.append(parts[1])
    m=re.search(r'(\d+_png\.rf\.[0-9a-f]+)$',stem)
    if m:candidates.append(m.group(1))
    for rank,key in enumerate(candidates,1):
        matches=lookup.get(key,[])
        if matches:
            require(len(matches)==1,f'Ambiguous historical label {key}: {matches}')
            return matches[0],rank
    raise RuntimeError(f'Missing label: {path}')


# The sole multi-box exception from the outcome-blind 106-image annotation audit.
NESTED_LABEL = '17_png.rf.df9f5279fb8e54bc270b370f515feaa2.txt'
NESTED_REL = 'test/10/Soil_Moisture_September-8_17_png.rf.df9f5279fb8e54bc270b370f515feaa2.jpg'
NESTED_ROWS = [(2., .5953125, .39140625, .00078125, .009375),
               (2., .67109375, .48046875, .17734375, .24296875)]


def annotation_boxes(path,w,h,relative_path=None):
    rows=[x.split() for x in path.read_text().splitlines() if x.strip()]
    require(bool(rows) and all(len(r)==5 for r in rows),f'Invalid YOLO ROI format: {path}')
    nums=[tuple(map(float,r)) for r in rows];boxes=[];norm=[]
    for cls,cx,cy,bw,bh in nums:
        require(all(math.isfinite(x) for x in (cls,cx,cy,bw,bh)) and cls==int(cls) and 0<=cls<=10 and 0<=cx<=1 and 0<=cy<=1 and 0<bw<=1 and 0<bh<=1,f'Invalid label: {path}')
        xy=[cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2];norm.append(xy)
        box=[max(0,int(xy[0]*w)),max(0,int(xy[1]*h)),min(w,int(xy[2]*w)),min(h,int(xy[3]*h))]
        require(0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h,f'Empty bbox: {path}')
        boxes.append(box)
    selected=0
    if len(rows)>1:
        require(path.name==NESTED_LABEL and relative_path==NESTED_REL and nums==NESTED_ROWS,
                f'Unexpected multi-ROI annotation: {path}; stop for review')
        def contains(outer,inner):
            return outer[0]<=inner[0] and outer[1]<=inner[1] and outer[2]>=inner[2] and outer[3]>=inner[3]
        require(contains(norm[1],norm[0]) and contains(boxes[1],boxes[0]),'Audited nested ROI no longer contained')
        selected=1
    else:
        require(relative_path!=NESTED_REL,'Audited annotation changed; stop for review')
    return dict(bbox=boxes[selected], historical_bbox=boxes[0], annotated_boxes=boxes,
                annotation_rows=[list(r) for r in nums], raw_label_class=int(nums[0][0]),
                annotation_count=len(rows), reconstruction_box_index=selected,
                annotation_policy='audited_nested_outer_box' if selected else 'single_box')


def box_from_label(path,w,h,relative_path=None):
    meta=annotation_boxes(path,w,h,relative_path)
    return meta['bbox'],meta['raw_label_class']


def read_img(p):
    x=cv2.imread(str(p));require(x is not None and x.ndim==3 and x.shape[2]==3,f'Unreadable image: {p}');return x


def black(im,box):
    x1,y1,x2,y2=box;x=im.copy();x[y1:y2,x1:x2]=0;return x


def outside_equal(original,edited,box):
    x1,y1,x2,y2=box;m=np.ones(original.shape[:2],bool);m[y1:y2,x1:x2]=False
    return bool(np.array_equal(original[m],edited[m]))


def repair(im,box,gen):
    # Reuse exact validated search and feathering; prohibit Tier 3 or flat fill.
    original=im.copy()
    repaired,d=gen.repair_donor_roi(im,tuple(box))
    x1,y1,x2,y2=box; a,b,c,e=map(int,d['region']);sx_sy=d.get('selected_source')
    h,w=im.shape[:2]
    require(0<=a<=x1<x2<=c<=w and 0<=b<=y1<y2<=e<=h,'Repair footprint does not contain ROI')
    require(d['tier'] in (1,2) and d['repair_admissible'] is True and d['candidate_count']>0 and sx_sy is not None,'No admissible tier 1/2 repair')
    sx,sy=map(int,sx_sy);sw,sh=c-a,e-b
    require(0<=sx<sx+sw<=w and 0<=sy<sy+sh<=h,'Out-of-bounds source patch')
    require(sx+sw<=a or sx>=c or sy+sh<=b or sy>=e,'Source patch overlaps removal area')
    require(np.array_equal(im,original) and repaired.shape==im.shape and repaired.dtype==im.dtype,'Bad repair output')
    # Force alpha=1 inside annotated ROI; same source patch, no residual original signal via blending.
    patch=im[sy:sy+sh,sx:sx+sw]
    core=patch[y1-b:y2-b,x1-a:x2-a]
    pre=bool(np.array_equal(repaired[y1:y2,x1:x2],core))
    repaired[y1:y2,x1:x2]=core
    require(np.array_equal(repaired[y1:y2,x1:x2],core),'ROI not fully replaced')
    require(outside_equal(im,repaired,[a,b,c,e]),'Pixels outside repair footprint changed')
    changed=np.any(repaired[y1:y2,x1:x2]!=im[y1:y2,x1:x2],axis=2)
    require(bool(changed.any()),'No actual ROI pixel change')
    require(np.any(np.std(core.astype(float),axis=(0,1))>0),'Constant-color ROI replacement')
    d=dict(d);d['original_feather_core_already_exact']=pre;d['core_forced_full_replacement']=True
    d['roi_changed_pixel_fraction']=float(changed.mean());d['repair_area_fraction']=(sw*sh)/(w*h)
    d['roi_area_fraction']=((x2-x1)*(y2-y1))/(w*h)
    d['generator_qa_metrics_before_core_override']=d.pop('qa_metrics',None)
    stats=gen.get_surround_stats(im,a,b,c,e)
    region=repaired[b:e,a:c];gray=cv2.cvtColor(region,cv2.COLOR_BGR2GRAY)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    d['final_qa_metrics']={
        'delta_channel_mean':float(np.linalg.norm(region.reshape(-1,3).mean(0)-stats['mean'])),
        'delta_channel_std':float(np.linalg.norm(region.reshape(-1,3).std(0)-stats['std'])),
        'delta_gradient_energy':abs(float(np.sqrt(gx**2+gy**2).mean())-stats['grad_mean'])}
    return repaired,d


def save_png(path,im):
    require(cv2.imwrite(str(path),im),f'Cannot write {path}')
    require(np.array_equal(read_img(path),im),f'Lossless roundtrip failed {path}')
    return sha(path)


def thumb(im,box=None,region=None,size=(164,138)):
    rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);p=Image.fromarray(rgb);p.thumbnail(size)
    out=Image.new('RGB',size,'white');ox=(size[0]-p.width)//2;oy=(size[1]-p.height)//2;out.paste(p,(ox,oy))
    draw=ImageDraw.Draw(out)
    for bb,color in [(region,'#00e5ff'),(box,'#ffff00')]:
        if bb is not None:
            x1,y1,x2,y2=bb;w,h=im.shape[1],im.shape[0]
            draw.rectangle((ox+x1*p.width/w,oy+y1*p.height/h,ox+(x2-1)*p.width/w,oy+(y2-1)*p.height/h),outline=color,width=1)
    return out


def sheets(out,records):
    qa=out/'qa';qa.mkdir();headers=['Original + boxes','Historical ROI black','Padded black','Reconstructed','Original close-up','Repair close-up']
    for start in range(0,len(records),8):
        group=records[start:start+8];canvas=Image.new('RGB',(6*174,36+len(group)*162),'white');dr=ImageDraw.Draw(canvas)
        for j,h in enumerate(headers):dr.text((j*174+5,10),h,fill='black')
        for i,r in enumerate(group):
            y=36+i*162;orig=read_img(DATA/r['relative_path']);box=r['bbox'];x1,y1,x2,y2=box
            dr.text((4,y),f"{r['id']} {r['source']} L{r['true_class']} " + (f"tier {r['repair']['tier']}; {r['repair']['candidate_support']}" if r.get('repair') else 'REPAIR FAILED'),fill='black')
            if not r.get('repair'):
                canvas.paste(thumb(orig,box), (5,y+18));continue
            reg=r['repair']['region'];a,b,c,e=reg;rr=read_img(out/r['reconstructed_path'])
            imgs=[thumb(orig,box,reg),thumb(black(orig,r['historical_bbox'])),thumb(black(orig,reg)),thumb(rr,box,reg),thumb(orig[b:e,a:c]),thumb(rr[b:e,a:c])]
            for j,img in enumerate(imgs):canvas.paste(img,(j*174+5,y+18))
        canvas.save(qa/f'qa_{start//8+1:02d}.png')


def prepare(out):
    require(not out.exists(),f'Output already exists: {out}; use a new --run-id, never overwrite')
    gen=module(GEN,GEN_SHA); require(sha(EVAL)==EVAL_SHA,'Frozen evaluator source hash mismatch'); rows=inventory();lookup=label_index()
    ck=REPO/'results/mambavision_fullimage_best_model.pth';require(sha(ck)==CHECKPOINT_SHA,'Frozen classifier checkpoint hash mismatch')
    out.mkdir(parents=True);(out/'reconstructed').mkdir();records=[];issues=[]
    for i,(label,rel,s) in enumerate(rows):
        ident=f't{i:03d}';path=DATA/rel;im=read_img(path);h,w=im.shape[:2]
        lp,rank=resolve_label(path,lookup);annotation=annotation_boxes(lp,w,h,rel);box=annotation['bbox']
        r=dict(id=ident,relative_path=rel,source=s,true_class=label,label_path=str(lp),label_sha256=sha(lp),label_resolution_rank=rank,image_shape=[h,w],original_sha256=sha(path),**annotation)
        if annotation['annotation_count']>1:print(f'Audited nested ROI {ident}: historical={annotation["historical_bbox"]} reconstruction={box}',flush=True)
        try:
            repaired,d=repair(im,box,gen);r['repair']=d;r['reconstructed_path']=f'reconstructed/{ident}.png';r['reconstructed_sha256']=save_png(out/r['reconstructed_path'],repaired)
        except Exception as ex:
            issues.append(dict(id=ident,issue=str(ex)));r['repair']=None;r['issue']=str(ex)
        records.append(r)
        if (i+1)%10==0:print(f'Prepared {i+1}/106; repair issues={len(issues)}',flush=True)
    require([r['id'] for r in records if r['annotation_count']>1]==['t103'],'Multi-ROI cohort differs from audit')
    sheets(out,records)
    manifest=dict(version='laser-removal-v2',inventory_sha256=INVENTORY_SHA,generator_sha256=sha(GEN),evaluator_sha256=EVAL_SHA,script_sha256=sha(Path(__file__)),checkpoint_sha256=CHECKPOINT_SHA,opencv=cv2.__version__,conditions=list(CONDITIONS),records=records,issues=issues,qa_sha256={p.name:sha(p) for p in sorted((out/'qa').glob('*.png'))},scope='Original unsanitized test cohort; historical first-box black mask, padded black, same-image texture replacement with complete ROI core overwrite. One audited nested two-box annotation uses the containing outer box for reconstruction and padded black; all other targets unchanged. No inference at preparation. No repair-quality based exclusions.')
    dump(out/'prepare_manifest.json',manifest)
    report=dict(status='PREPARE_PASS' if not issues else 'PREPARE_FAIL',n_targets=len(records),multi_roi_targets=[r['id'] for r in records if r['annotation_count']>1],n_repairs=sum(r['repair'] is not None for r in records),tier_counts=dict(collections.Counter(str(r['repair']['tier']) for r in records if r['repair'])),weak_support_count=sum(r['repair']['weak_candidate_support'] for r in records if r['repair']),source_counts=dict(collections.Counter(r['source'] for r in records)),manifest_sha256=sha(out/'prepare_manifest.json'),issues=issues,visual_QA='Required before inference; no proof of absence of all residual halo or reconstruction artifacts')
    dump(out/'prepare_report.json',report);print(json.dumps(report,indent=2));print('OUTPUT:',out)
    return 0 if not issues else 1


def metrics(rows):
    from sklearn.metrics import confusion_matrix,cohen_kappa_score,f1_score
    y=np.array([r['true_class'] for r in rows]);p=np.array([r['pred_class'] for r in rows]);d=np.abs(y-p);cm=confusion_matrix(y,p,labels=list(range(11)));present=cm.sum(1)>0
    q=float(cohen_kappa_score(y,p,labels=list(range(11)),weights='quadratic'))
    return dict(n=len(rows),correct=int((d==0).sum()),accuracy=float((d==0).mean()),mae=float(d.mean()),within_1_accuracy=float((d<=1).mean()),qwk=q if math.isfinite(q) else None,macro_f1_all_11=float(f1_score(y,p,labels=list(range(11)),average='macro',zero_division=0)),balanced_accuracy=float((cm.diagonal()[present]/cm.sum(1)[present]).mean()),mean_confidence=float(np.mean([r['confidence'] for r in rows])),confusion_matrix=cm.tolist())


def evaluate(out,approval):
    import torch
    from torchvision import transforms
    from torch.utils.data import Dataset,DataLoader
    require(approval and re.fullmatch('[0-9a-f]{64}',approval),'Provide reviewed prepare manifest hash')
    mf=out/'prepare_manifest.json';require(sha(mf)==approval,'Prepared manifest changed after review')
    m=json.loads(mf.read_text());require(not m['issues'] and len(m['records'])==106,'Preparation not fully admissible')
    require(m['script_sha256']==sha(Path(__file__)) and m['generator_sha256']==sha(GEN)==GEN_SHA and m['checkpoint_sha256']==CHECKPOINT_SHA,'Version mismatch')
    require(all(sha(out/'qa'/p)==h for p,h in m['qa_sha256'].items()),'QA sheets changed')
    inv=inventory();require([(r['true_class'],r['relative_path'],r['source']) for r in m['records']]==inv,'Test cohort changed')
    require(not (out/'evaluation').exists(),'Evaluation already exists; do not overwrite')
    ev=module(EVAL,EVAL_SHA);model,(tr,mp),info=ev.env_and_model(REPO,'classifier');require(info['checkpoint_sha256']==CHECKPOINT_SHA,'Checkpoint changed')
    # Historical cv2 RGB decode then PIL resize, FP32, batch 16. Use identical arrays for all conditions.
    arrays={c:[] for c in CONDITIONS}
    for r in m['records']:
        p=DATA/r['relative_path'];lp=Path(r['label_path']);require(sha(p)==r['original_sha256'] and sha(lp)==r['label_sha256'],f"Input hash mismatch {r['id']}")
        im=read_img(p);h,w=im.shape[:2];annotation=annotation_boxes(lp,w,h,r['relative_path']);box=annotation['bbox'];require(all(r.get(k)==v for k,v in annotation.items()) and [h,w]==r['image_shape'],'ROI or shape changed')
        rp=out/r['reconstructed_path'];require(sha(rp)==r['reconstructed_sha256'],'Reconstruction hash changed')
        rec=read_img(rp);a,b,c,e=r['repair']['region'];x1,y1,x2,y2=box;sx,sy=r['repair']['selected_source'];require(outside_equal(im,rec,[a,b,c,e]) and np.array_equal(rec[y1:y2,x1:x2],im[sy+y1-b:sy+y2-b,sx+x1-a:sx+x2-a]),'Pixel QA failed at evaluation')
        for cond,img in [('original',im),('roi_black',black(im,annotation['historical_bbox'])),('padded_black',black(im,[a,b,c,e])),('reconstructed',rec)]:arrays[cond].append(img)
    class Cohort(Dataset):
        def __init__(self,arr):self.arr=arr
        def __len__(self):return len(self.arr)
        def __getitem__(self,i):return tr(Image.fromarray(cv2.cvtColor(self.arr[i],cv2.COLOR_BGR2RGB)))
    dest=out/'evaluation';dest.mkdir();allrows={}
    for cond in CONDITIONS:
        rows=[];loader=DataLoader(Cohort(arrays[cond]),batch_size=16,shuffle=False,num_workers=0)
        with torch.inference_mode():
            for x in loader:
                logits=model(x.to('cuda:0')).float();require(logits.ndim==2 and logits.shape[1]==11 and bool(torch.isfinite(logits).all()),'Nonfinite or invalid model output')
                probs=torch.softmax(logits,dim=1).cpu().numpy();ls=logits.cpu().numpy()
                for raw,p in zip(ls,probs):
                    r=m['records'][len(rows)];pred=mp[int(raw.argmax())];l=[0.]*11;v=[0.]*11
                    for i,j in mp.items():l[j]=float(raw[i]);v[j]=float(p[i])
                    rows.append(dict(id=r['id'],relative_path=r['relative_path'],source=r['source'],true_class=r['true_class'],condition=cond,pred_class=pred,confidence=v[pred],logit_vector=l,prob_vector=v,correct=pred==r['true_class'],repair_tier=r['repair']['tier'],weak_support=r['repair']['weak_candidate_support']))
        require(len(rows)==106,'Incomplete predictions');allrows[cond]=rows
        print(cond,metrics(rows),flush=True)
        # Gate before interpreting experimental conditions.
        expected={'original':101,'roi_black':91}.get(cond)
        if expected is not None and sum(r['correct'] for r in rows)!=expected:
            dump(dest/'BASELINE_MISMATCH.json',dict(condition=cond,expected=expected,observed=sum(r['correct'] for r in rows),rows=rows));raise RuntimeError('Historical baseline not reproduced. Stop and investigate; do not interpret new conditions.')
    flat=[r for c in CONDITIONS for r in allrows[c]];predpath=dest/'predictions.jsonl';predpath.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in flat))
    summaries={c:metrics(rs) for c,rs in allrows.items()};contrasts={}
    for a,b in [('roi_black','original'),('padded_black','original'),('reconstructed','original'),('reconstructed','roi_black'),('reconstructed','padded_black')]:
        p,q=allrows[a],allrows[b];require([r['id'] for r in p]==[r['id'] for r in q],'Pair alignment failed')
        contrasts[f'{a}_minus_{b}']=dict(n=len(p),accuracy_delta=summaries[a]['accuracy']-summaries[b]['accuracy'],mae_delta=summaries[a]['mae']-summaries[b]['mae'],correct_to_incorrect=sum(not x['correct'] and y['correct'] for x,y in zip(p,q)),incorrect_to_correct=sum(x['correct'] and not y['correct'] for x,y in zip(p,q)),prediction_changed=sum(x['pred_class']!=y['pred_class'] for x,y in zip(p,q)))
    summary=dict(n_targets=106,n_rows=len(flat),model_environment=info,prepare_manifest_sha256=approval,conditions=summaries,paired_contrasts=contrasts,limitations=['Original unsanitized test images, matching historical masking protocol. For t103 only, historical ROI-black masks the first tiny box, whereas reconstructed and padded-black use the outer containing annotation; direct ROI-black vs reconstruction is not area matched for that target.','Reconstruction is a synthetic same-image patch, not a measured laser-off capture. Complete core replacement does not establish absence of all halo outside annotated box.','Padded black matches footprint, not exact modified-pixel count; no additive or causal laser-contribution interpretation.','Image-level descriptive comparisons only; formal uncertainty and physical-sample dependence remain outstanding.'])
    dump(dest/'summary.json',summary);dump(dest/'PASS.json',dict(status='PASS',n_targets=106,n_rows=424,artifact_sha256={p.name:sha(p) for p in (predpath,dest/'summary.json')}));print('FULL LASER REMOVAL PASS: 424 rows; outputs:',dest)
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['prepare','evaluate'],required=True);p.add_argument('--run-id',default='v2');p.add_argument('--approved-manifest-sha256');a=p.parse_args();require(re.fullmatch('[A-Za-z0-9_-]+',a.run_id),'Invalid run id');out=REPO/'results/phase8a'/f'laser_removal_{a.run_id}'
    require(os.environ.get('CONDA_DEFAULT_ENV')=='mambavision','Activate mambavision environment')
    return prepare(out) if a.stage=='prepare' else evaluate(out,a.approved_manifest_sha256)

if __name__=='__main__':sys.exit(main())
