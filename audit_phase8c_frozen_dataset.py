#!/usr/bin/env python3
"""Independent, read-only Phase 8C full-composite audit. Requires cv2, numpy.
Rechecks actual sanitized ROI pixels, label/source identity, eligibility and counts.
Never regenerates images or changes repository files; writes a new JSON report.
"""
import argparse, hashlib, json, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np

EXTS={'.png','.jpg','.jpeg'}

def source(n):
    for prefix,s in [('Soil-Moisture-v4-IR-','v4-IR'),('Soil-Moisture-v4-UV-','v4-UV'),('Soil-Moisture-v4-','v4'),('Soil-Moisture-IR-','IR'),('Soil-Moisture-1_','5sagf'),('Soil_Moisture_September-','September'),('Soil_Moisture_Stir_September-','Stir-Sept')]:
        if n.startswith(prefix):return s
    return 'Unknown'

def eligible(t,d,c):
    if t['id']==d['id']:return False
    ss=t['source']==d['source'];sc=t['class']==d['class']
    return (ss and sc) if c=='A' else (ss and not sc) if c=='B' else (not ss and not sc) if c=='C' else False

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--manifest',type=Path)
    p.add_argument('--sanitized-val',type=Path,default=Path('/data/Grace/Master_Detection_overlay_sanitized/val'))
    p.add_argument('--output-parent',type=Path,default=Path.home()/'paper2_evidence_exports')
    a=p.parse_args();repo=a.repo.resolve();mf=(a.manifest or repo/'results/phase8c/full/composite_metadata.json').resolve();val=a.sanitized_val.resolve();out=a.output_parent.expanduser().resolve()
    if out==repo or repo in out.parents:p.error('Output must be outside the repository')
    if not mf.is_file():p.error(f'Manifest missing: {mf}')
    if not (val/'images').is_dir() or not (val/'labels').is_dir():p.error(f'Sanitized val images/labels missing: {val}')
    records=json.loads(mf.read_text());idx={};issues=[];warnings=[]
    def fail(message,**kw):issues.append({'issue':message,**kw})
    for path in sorted((val/'images').iterdir()):
        if path.suffix.lower() not in EXTS:continue
        tid=path.stem;img=cv2.imread(str(path));lp=val/'labels'/f'{tid}.txt'
        if tid in idx:fail('Duplicate sanitized stem',target=tid);continue
        if img is None or not lp.is_file():fail('Unreadable image or missing label',target=tid);continue
        try:
            rows=[x.split() for x in lp.read_text().splitlines() if x.strip()]
            if len(rows)!=1 or len(rows[0])!=5:raise ValueError('Expected exactly one YOLO bbox')
            cls,cx,cy,w,h=map(float,rows[0]);H,W=img.shape[:2];box=[max(0,int((cx-w/2)*W)),max(0,int((cy-h/2)*H)),min(W,int((cx+w/2)*W)),min(H,int((cy+h/2)*H))]
            if cls!=int(cls) or not 0<=cls<=10 or not (0<=box[0]<box[2]<=W and 0<=box[1]<box[3]<=H):raise ValueError('Invalid class or bbox')
        except Exception as e:fail('Invalid label',target=tid,detail=str(e));continue
        s=source(path.name)
        if s=='Unknown':fail('Unknown source',target=tid)
        idx[tid]={'id':tid,'source':s,'class':int(cls),'bbox':box,'path':path,'image':img}
    if len(idx)!=203:fail('Unexpected sanitized target count',actual=len(idx),expected=203)
    if len(records)!=1760:fail('Unexpected manifest composite count',actual=len(records),expected=1760)
    expected={}; groups=defaultdict(list);seen=set();used_donors=set();pixel_checked=0;pixel_pass=0;donor_meta={};hashes={}
    for tid,t in idx.items():
        for c in 'ABC':expected[(tid,c)]={did for did,d in idx.items() if eligible(t,d,c)}
    def path_for(raw,donor=False):
        if not raw:return None
        pp=Path(raw);candidates=[pp] if pp.is_absolute() else [repo/pp,mf.parent/pp]
        # Support relocated bundle using exact basename only in canonical full output directory.
        candidates.append((mf.parent/'repaired_donors' if donor else mf.parent)/pp.name)
        present=list(dict.fromkeys(x.resolve() for x in candidates if x.is_file()))
        if len(present)!=1:return None
        return present[0]
    for r in records:
        cid=r.get('composite_id');tid=r.get('target_id');did=r.get('donor_id');c=r.get('condition');groups[(tid,c)].append(r)
        if cid is None or cid in seen:fail('Missing/duplicate composite ID',composite_id=cid)
        seen.add(cid)
        if tid not in idx or did not in idx or c not in ('A','B','C'):fail('Unresolved target/donor or invalid condition',composite_id=cid);continue
        t,d=idx[tid],idx[did];used_donors.add(did)
        if not eligible(t,d,c):fail('A/B/C eligibility violation against sanitized index',composite_id=cid)
        if (r.get('target_source'),r.get('target_class'),r.get('donor_source'),r.get('donor_class'))!=(t['source'],t['class'],d['source'],d['class']):fail('Metadata source/class differs from sanitized index',composite_id=cid)
        if r.get('target_bbox')!=t['bbox']:fail('Target bbox mismatch',composite_id=cid,manifest_bbox=r.get('target_bbox'),label_bbox=t['bbox'])
        if r.get('roi_integrity_ok') is not True:fail('Stored ROI flag false/missing',composite_id=cid)
        if r.get('repair_admissible') is not True:fail('Non-admissible/missing repair flag',composite_id=cid)
        dp=path_for(r.get('repaired_donor_path'),True)
        if dp is None or dp.stat().st_size==0:fail('Missing, ambiguous or empty repaired donor file',composite_id=cid)
        current=(r.get('repair_tier'),r.get('repair_candidate_count'),r.get('repair_method'),str(dp))
        if did in donor_meta and donor_meta[did]!=current:fail('Inconsistent cached donor metadata',composite_id=cid,donor=did)
        donor_meta[did]=current
        cp=path_for(r.get('composite_path'))
        if cp is None:fail('Missing or ambiguous composite path',composite_id=cid);continue
        img=cv2.imread(str(cp));x1,y1,x2,y2=t['bbox']
        if img is None or img.shape!=t['image'].shape:fail('Composite decode/shape mismatch',composite_id=cid);continue
        pixel_checked+=1
        diff=np.abs(img[y1:y2,x1:x2].astype(np.int16)-t['image'][y1:y2,x1:x2].astype(np.int16));maxdiff=int(diff.max())
        if maxdiff:fail('Actual target ROI pixels differ',composite_id=cid,max_abs_difference=maxdiff)
        else:pixel_pass+=1
    for (tid,c),ids in expected.items():
        rows=groups.get((tid,c),[]);wanted=min(3,len(ids));actual=len(rows)
        if actual!=wanted:fail('Donor count does not match locked eligibility',target=tid,condition=c,expected=wanted,actual=actual)
        if len({r.get('donor_id') for r in rows})!=actual:fail('Repeated donor within target-condition',target=tid,condition=c)
        for r in rows:
            if r.get('donor_count_eligible')!=len(ids) or r.get('donor_count_used')!=wanted:fail('Stored donor counts differ from independent index',composite_id=r.get('composite_id'))
    cond_counts=dict(Counter(r.get('condition') for r in records));eligible_counts={c:sum(bool(v) for (tid,cc),v in expected.items() if cc==c) for c in 'ABC'}
    if eligible_counts!={'A':199,'B':203,'C':203}:fail('Unexpected eligible target counts',actual=eligible_counts)
    report={'manifest':str(mf),'manifest_sha256':hashlib.sha256(mf.read_bytes()).hexdigest(),'sanitized_val':str(val),'indexed_targets':len(idx),'composites':len(records),'condition_counts':cond_counts,'eligible_targets':eligible_counts,'unique_donors':len(used_donors),'tier_counts':dict(Counter(str(v[0]) for v in donor_meta.values())),'weak_support_count':sum(isinstance(v[1],int) and v[1]<=3 for v in donor_meta.values()),'pixel_checked':pixel_checked,'pixel_exact_pass':pixel_pass,'issue_count':len(issues),'issues':issues,'warnings':warnings,'status':'PASS' if not issues and pixel_checked==len(records) and pixel_pass==len(records) else 'FAIL','scope':'Independent pixel equality, identity, and eligibility checks; not an assessment of visual artifacts, residual halo, or model robustness. Does not replay seeded donor selection or validate physical-sample independence.'}
    out.mkdir(parents=True,exist_ok=True);path=out/f'phase8c_independent_audit_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json'
    with path.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='issues'},indent=2));print(f'UPLOAD REPORT: {path}');return 0 if report['status']=='PASS' else 1
if __name__=='__main__':sys.exit(main())
