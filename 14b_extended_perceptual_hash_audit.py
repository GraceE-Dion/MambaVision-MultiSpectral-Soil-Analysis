#!/usr/bin/env python3
"""Read-only dHash extension of five-source script 69, pinned to verified 14A.
No training, inference, image modification, or physical-sample identity claims.
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, __version__ as PIL_VERSION
import importlib
m = importlib.import_module('14a_five_seven_dataset_reconciliation')
APPROVED = '3536b9d31ffeac485b2bf518f76900b04230775532463d02c8af0d0b3924e7cc'
THRESHOLDS = (0, 10, 20, 40)


def require(ok, msg):
    if not ok: raise RuntimeError(msg)


def dhash(path):
    with Image.open(path) as im:
        g = im.convert('L').resize((17, 16), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def historical_order(r):
    # Script 69 sorted split directories, then *string* class folder names,
    # then filenames. Keep Level 10 before Level 2, as in that script.
    return (r['rel'].split('/')[0], r['rel'].split('/')[1], r['file'])


def identity(r): return (r['source'], r['id'])


def scan_hashes(root, expected, prefixes):
    rows, aug, issues = m.scan(root, prefixes)
    require(not issues, f'Scan issues: {issues}')
    require(rows == expected, f'Inventory or image bytes changed: {root}')
    hashes = {}
    for r in rows:
        p = root / r['rel']
        hashes[identity(r)] = dhash(p)
    return rows, hashes, aug


def nearest(held, held_hash, train, train_hash):
    # All comparisons use an original-only training pool. The primary result
    # uses first argmin, reproducing script 69. Record all tied minima too.
    train = sorted(train, key=historical_order)
    T = np.stack([train_hash[identity(r)] for r in train])
    rows = []
    for r in sorted(held, key=historical_order):
        d = np.count_nonzero(T != held_hash[identity(r)], axis=1)
        i = int(d.argmin()); n = train[i]
        tied = np.flatnonzero(d == d[i]); levels = sorted({train[j]['level'] for j in tied})
        def restricted(same):
            idx = [j for j,t in enumerate(train) if (t['source'] == r['source']) == same]
            if not idx: return None
            j = min(idx, key=lambda j: int(d[j])); t = train[j]
            return {'bits':int(d[j]),'nearest_source':t['source'],'nearest_id':t['id'],
                    'nearest_level':t['level'],'correct':t['level']==r['level']}
        rows.append({'split':r['split'],'source':r['source'],'id':r['id'],'rel':r['rel'],'level':r['level'],
                     'bits':int(d[i]),'nearest_train':n['rel'],'nearest_source':n['source'],
                     'nearest_id':n['id'],'nearest_level':n['level'],'same_level':n['level']==r['level'],
                     'same_source':n['source']==r['source'],'tie_count':int(len(tied)),
                     'tied_levels':levels,'all_ties_correct':levels==[r['level']],
                     'any_tie_correct':r['level'] in levels,
                     'same_source_nearest':restricted(True),'cross_source_nearest':restricted(False)})
    return rows


def stats(rows):
    if not rows: return {'n':0}
    n=len(rows); ds=[r['bits'] for r in rows]
    return {'n':n,'correct':sum(r['same_level'] for r in rows),
            'accuracy':sum(r['same_level'] for r in rows)/n,
            'median_bits':float(np.median(ds)),'min_bits':min(ds),'max_bits':max(ds),
            'thresholds':{str(t):{'n':sum(r['bits']<=t for r in rows),
                                 'correct':sum(r['bits']<=t and r['same_level'] for r in rows)} for t in THRESHOLDS},
            'same_source':sum(r['same_source'] for r in rows),
            'tied_minimum':sum(r['tie_count']>1 for r in rows),
            'mixed_label_ties':sum(len(r['tied_levels'])>1 for r in rows),
            'all_ties_correct':sum(r['all_ties_correct'] for r in rows),
            'any_tie_correct':sum(r['any_tie_correct'] for r in rows),
            'nearest_source_counts':dict(collections.Counter(r['nearest_source'] for r in rows))}


def summarize(rows):
    return {s:{'overall':stats([r for r in rows if r['split']==s]),
               'by_source':{src:stats([r for r in rows if r['split']==s and r['source']==src])
                            for src in sorted({r['source'] for r in rows if r['split']==s})}}
            for s in ('validation','test')}


def exact_groups(rows):
    groups=collections.defaultdict(list)
    for r in rows: groups[r['sha256']].append(r)
    return [{'sha256':h,'members':[r['rel'] for r in v]} for h,v in groups.items()
            if len({r['split'] for r in v})>1]


def legacy_checks(s):
    t=s['test']['overall']; v=s['validation']['overall']
    checks={}
    for name,r,expected in [('test',t,{'n':90,'correct':90,'same_source':55,'median_bits':1,'min_bits':0,'max_bits':57}),
                            ('validation',v,{'n':180,'correct':177,'same_source':108,'median_bits':1,'min_bits':0,'max_bits':57})]:
        for k,x in expected.items(): checks[f'{name}_{k}'] = {'expected':x,'actual':r[k],'match':x==r[k]}
    for name,r,expected in [('test',t,{0:(28,None),10:(70,70),20:(76,76),40:(89,89)}),
                            ('validation',v,{0:(50,None),10:(140,138),20:(141,139),40:(172,170)})]:
        for k,(n,c) in expected.items():
            act=r['thresholds'][str(k)]
            checks[f'{name}_threshold_{k}']={'expected':{'n':n,'correct':c},'actual':act,'match':act['n']==n and (c is None or act['correct']==c)}
    for src,n in {'5sagf':0,'IR':0,'v4':35,'v4-IR':15,'v4-UV':20}.items():
        act=s['test']['by_source'][src]['thresholds']['10']['n']; checks[f'test_{src}_within10']={'expected':n,'actual':act,'match':n==act}
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('results/reconciliation/five_seven_v1/reconciliation.json'))
    p.add_argument('--out',type=Path,default=Path('results/reconciliation/perceptual_hash_v1'))
    a=p.parse_args(); out=a.out.resolve()
    require(not out.exists(),f'Output exists: {out}; select new --out')
    require(m.sha(a.manifest)==APPROVED,'14A manifest SHA mismatch; do not bypass')
    d=json.loads(a.manifest.read_text()); require(d['status']=='PASS','14A did not pass')
    require(d['script_sha256']==m.sha(Path(m.__file__)),'14A script differs from approved version')
    for roots in d['input_paths'].values():
        for root in roots: require(Path(root).resolve()!=out and Path(root).resolve() not in out.parents,'Output inside input tree')
    report={'script_sha256':m.sha(Path(__file__)),'approved_14a_sha256':APPROVED,
            'environment':{'python':sys.version,'numpy':np.__version__,'pillow':PIL_VERSION},
            'method':'grayscale PIL Lanczos 17x16, horizontal strict greater-than, Hamming over 256 bits; historical first argmin',
            'analyses':{},'limitations':['dHash proximity is not verified physical-sample identity.','Thresholds are descriptive, not calibrated duplicate criteria.','No causal inference about model use of context.','Crops are historical padded crops, not exact isolated laser masks.']}
    all_records=[]
    for rep in ('whole','crops'):
        ar,br=map(Path,d['input_paths'][rep]); inv=d['analyses'][rep]
        A,ah,aa=scan_hashes(ar,inv['five_inventory'],m.FIVE)
        B,bh,ba=scan_hashes(br,inv['seven_inventory'],m.SEVEN)
        require(all(np.array_equal(h,bh[k]) for k,h in ah.items()),f'Shared dHash disagreement: {rep}')
        at=[r for r in A if r['split']=='train']; bt=[r for r in B if r['split']=='train']
        av=[r for r in A if r['split']!='train']; bv=[r for r in B if r['split']!='train']
        # Three panels: legacy cohort/pool, expanded cohort/pool, and common
        # cohort with expanded pool (derived from expanded panel, not rerun).
        legacy=nearest(av,ah,at,ah); expanded=nearest(bv,bh,bt,bh)
        byid={identity(r):r for r in expanded}; common=[byid[identity(r)] for r in legacy]
        require(all(y['bits']<=x['bits'] for x,y in zip(legacy,common)), 'Expanded pool min distance increased')
        for panel,rows in [('five',legacy),('seven',expanded)]:
            all_records.extend(dict(representation=rep,panel=panel,**r) for r in rows)
        report['analyses'][rep]={'five':summarize(legacy),'seven':summarize(expanded),'common_with_seven_train':summarize(common),
                                'additional_sources_with_seven_train':summarize([r for r in expanded if r['source'] not in m.COMMON]),
                                'exact_cross_split_groups':{'five':exact_groups(A),'seven':exact_groups(B)},
                                'common_pool_change':{s:{'n':sum(x['split']==s for x in legacy),
                                  'distance_decreased':sum(x['split']==s and y['bits']<x['bits'] for x,y in zip(legacy,common)),
                                  'correct_to_wrong':sum(x['split']==s and x['same_level'] and not y['same_level'] for x,y in zip(legacy,common)),
                                  'wrong_to_correct':sum(x['split']==s and not x['same_level'] and y['same_level'] for x,y in zip(legacy,common))} for s in ('validation','test')},
                                'augmented_excluded':{'five':aa,'seven':ba}}
        for panel in ('five','seven','common_with_seven_train'):
            print(rep,panel, json.dumps({s:report['analyses'][rep][panel][s]['overall'] for s in ('test','validation')}),flush=True)
    report['historical_whole_reproduction']=legacy_checks(report['analyses']['whole']['five'])
    passed=all(x['match'] for x in report['historical_whole_reproduction'].values())
    require(len(all_records)==1158,'Unexpected nearest-neighbor record count')
    report['status']='PASS' if passed else 'REVIEW_HISTORICAL_REPRODUCTION'
    out.mkdir(parents=True,exist_ok=False)
    with (out/'nearest_neighbours.jsonl').open('w') as f:
        for r in all_records: f.write(json.dumps(r,allow_nan=False)+'\n')
    report['nearest_neighbours_sha256']=m.sha(out/'nearest_neighbours.jsonl')
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('EXTENDED HASH AUDIT',report['status'],'; records',len(all_records),'; evidence:',out,flush=True)
    if not passed: print('Historical discrepancies:',json.dumps({k:v for k,v in report['historical_whole_reproduction'].items() if not v['match']}))
    return 0 if passed else 2


if __name__=='__main__': sys.exit(main())
