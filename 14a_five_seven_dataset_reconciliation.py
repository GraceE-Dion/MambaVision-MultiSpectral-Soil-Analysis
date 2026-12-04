#!/usr/bin/env python3
"""Read-only five/seven-source original-image reconciliation; no training or dataset writes."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image

SPLITS = ('train', 'validation', 'test')
ALIASES = {'train':'train','validation':'validation','valid':'validation','val':'validation','test':'test'}
EXTS = {'.jpg','.jpeg','.png'}
FIVE = {'soil-moisture-v4':'v4','soil-moisture-v4-uv':'v4-UV','soil-moisture-v4-ir':'v4-IR',
        'soil-moisture-ir':'IR','soil-moisture-5sagf':'5sagf'}
SEVEN = {'Soil-Moisture-v4-3':'v4','Soil-Moisture-v4-UV-1':'v4-UV','Soil-Moisture-v4-IR-1':'v4-IR',
         'Soil-Moisture-IR-1':'IR','Soil-Moisture-1':'5sagf',
         'Soil_Moisture_September-8':'September','Soil_Moisture_Stir_September-4':'Stir-Sept'}
COMMON = set(FIVE.values())
EXPECTED = {'five':[632,180,90], 'seven':[717,203,106]}
SOURCE_COUNTS = {'v4':351,'v4-UV':202,'v4-IR':149,'IR':100,'5sagf':100,'September':68,'Stir-Sept':56}
FROZEN_SHA = '662b802f8508ff4d02e9a921968720cc999aa03e12b51614066aee894d8e16da'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def canonical(name, prefixes):
    for p in sorted(prefixes,key=len,reverse=True):
        if name.startswith(p+'_'):
            return prefixes[p],name[len(p)+1:]
    raise ValueError('Unknown source prefix: '+name)


def key(row): return (row['source'],row['id'])


def scan(root,prefixes):
    if not root.is_dir(): raise FileNotFoundError(str(root))
    rows=[]; aug=collections.Counter(); seen_splits=set(); issues=[]
    for sd in sorted(root.iterdir()):
        if not sd.is_dir() or sd.name not in ALIASES: continue
        split=ALIASES[sd.name]
        if split in seen_splits: raise ValueError('Duplicate split alias in '+str(root))
        seen_splits.add(split)
        for ld in sorted(sd.iterdir()):
            if not ld.is_dir(): continue
            if ld.name not in [str(i) for i in range(11)]:
                issues.append('Unexpected class directory: '+str(ld)); continue
            for p in sorted(ld.iterdir()):
                if not p.is_file() or p.suffix.lower() not in EXTS: continue
                if '_aug_' in p.name:
                    aug[split]+=1
                    if split!='train': issues.append('Augmented held-out image: '+str(p))
                    continue
                source,ident=canonical(p.name,prefixes)
                with Image.open(p) as im:
                    width,height=im.size
                    im.verify()
                rows.append(dict(split=split,level=int(ld.name),source=source,id=ident,
                                 file=p.name,rel=p.relative_to(root).as_posix(),sha256=sha(p),
                                 width=width,height=height))
    if seen_splits!=set(SPLITS): raise ValueError('Missing split(s) in '+str(root))
    rows.sort(key=lambda r:(SPLITS.index(r['split']),r['level'],r['rel']))
    return rows,dict(aug),issues


def counts(rows):
    return {'total':len(rows),'split':{s:sum(r['split']==s for r in rows) for s in SPLITS},
            'source':dict(collections.Counter(r['source'] for r in rows)),
            'source_split':{s:{p:sum(r['source']==s and r['split']==p for r in rows) for p in SPLITS}
                            for s in sorted({r['source'] for r in rows})},
            'class_split':{str(c):{s:sum(r['level']==c and r['split']==s for r in rows) for s in SPLITS}
                           for c in range(11)}}


def index(rows):
    d=collections.defaultdict(list)
    for r in rows:d[key(r)].append(r)
    return d


def pixel_equal(p,q):
    with Image.open(p) as a, Image.open(q) as b:
        a,b=a.convert('RGB'),b.convert('RGB')
        return a.size==b.size and a.tobytes()==b.tobytes()


def compare(a,b,aroot,broot):
    A,B=index(a),index(b); pairs=[]
    dup_a=[list(k) for k,v in A.items() if len(v)!=1]
    dup_b=[list(k) for k,v in B.items() if len(v)!=1]
    bsha=collections.defaultdict(list)
    for r in b:bsha[r['sha256']].append(r['rel'])
    for k in sorted(A.keys()&B.keys()):
        if len(A[k])!=1 or len(B[k])!=1:continue
        x,y=A[k][0],B[k][0]
        eq=x['sha256']==y['sha256']
        pairs.append(dict(source=k[0],id=k[1],five=x['rel'],seven=y['rel'],
                          five_split=x['split'],seven_split=y['split'],five_level=x['level'],seven_level=y['level'],
                          split_match=x['split']==y['split'],class_match=x['level']==y['level'],byte_match=eq,
                          rgb_pixel_match=eq or pixel_equal(aroot/x['rel'],broot/y['rel'])))
    a_only=[dict(r,seven_same_sha_paths=bsha.get(r['sha256'],[])) for k in sorted(A.keys()-B.keys()) for r in A[k]]
    b_only=[r for k in sorted(B.keys()-A.keys()) for r in B[k]]
    common_extra=[r for r in b_only if r['source'] in COMMON]
    summary={'matched_unique_ids':len(pairs),'split_matches':sum(p['split_match'] for p in pairs),
             'class_matches':sum(p['class_match'] for p in pairs),'byte_matches':sum(p['byte_match'] for p in pairs),
             'rgb_pixel_matches':sum(p['rgb_pixel_match'] for p in pairs),
             'matched_test_ids':sum(p['five_split']==p['seven_split']=='test' for p in pairs),
             'five_only':len(a_only),'seven_only':len(b_only),'unexpected_seven_only_common_source':len(common_extra),
             'duplicate_ids_five':dup_a,'duplicate_ids_seven':dup_b}
    return dict(summary=summary,pairs=pairs,five_only=a_only,seven_only=b_only)


def historical(rows,manifest,dataset):
    if not manifest.is_file():return {'status':'MISSING','path':str(manifest)}
    old=collections.defaultdict(list)
    with manifest.open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['dataset']==dataset and '_aug_' not in r['file']:
                old[(r['split'],int(r['level_or_classes']),r['file'])].append(r['sha256'])
    cur={(r['split'],r['level'],r['file']):r['sha256'] for r in rows}
    missing=sorted(set(old)-set(cur));extra=sorted(set(cur)-set(old))
    mismatches=[list(k) for k in sorted(set(cur)&set(old)) if old[k]!=[cur[k]]]
    return {'status':'MATCH' if not (missing or extra or mismatches) else 'REVIEW',
            'manifest_rows':sum(map(len,old.values())),'current_rows':len(rows),
            'missing':missing,'extra':extra,'hash_or_duplicate_mismatches':mismatches}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--five-root',type=Path,default=Path('/data/Grace/ViT_YOLO_5src'))
    p.add_argument('--seven-whole',type=Path,default=Path('/data/Grace/Master_Soil_Moisture'))
    p.add_argument('--seven-crops',type=Path,default=Path('/data/Grace/Master_Laser_Crops'))
    p.add_argument('--out',type=Path,default=Path('results/reconciliation/five_seven_v1'))
    a=p.parse_args();out=a.out.resolve()
    roots={'whole':(a.five_root/'Master_Soil_Moisture',a.seven_whole),
           'crops':(a.five_root/'Master_Laser_Crops',a.seven_crops)}
    for r in [a.five_root,a.seven_whole,a.seven_crops]:
        if out==r.resolve() or r.resolve() in out.parents:raise ValueError('Output inside input tree')
    if out.exists():raise FileExistsError('Output exists; use a new --out: '+str(out))
    prov=a.five_root/'provenance'; manifest=prov/'retained_files.csv';build=prov/'build_manifest.json'
    report={'script_sha256':sha(Path(__file__)),'input_paths':{k:[str(x) for x in v] for k,v in roots.items()},
            'historical_manifest_sha256':sha(manifest) if manifest.is_file() else None,
            'historical_build_manifest_sha256':sha(build) if build.is_file() else None,
            'historical_build_status':json.loads(build.read_text()) .get('status') if build.is_file() else None,
            'analyses':{}}
    for name,(ra,rb) in roots.items():
        print('Scanning',name,flush=True)
        try:
            ar,aa,ai=scan(ra,FIVE);br,ba,bi=scan(rb,SEVEN)
        except (FileNotFoundError,ValueError,OSError) as e:
            report['analyses'][name]={'status':'REVIEW','error':str(e)};continue
        comp=compare(ar,br,ra,rb);s=comp['summary']; ac,bc=counts(ar),counts(br)
        hist=historical(ar,manifest,'vit_whole_image' if name=='whole' else 'vit_laser_crops')
        frozen=hashlib.sha256(json.dumps([(r['split'],r['level'],r['rel'],r['source']) for r in br]).encode()).hexdigest()
        expected_counts=(list(ac['split'].values())==EXPECTED['five'] and list(bc['split'].values())==EXPECTED['seven']
                         and ac['source']=={k:v for k,v in SOURCE_COUNTS.items() if k in COMMON} and bc['source']==SOURCE_COUNTS)
        identity_ok=(expected_counts and not (ai or bi or s['duplicate_ids_five'] or s['duplicate_ids_seven'])
                     and s['matched_unique_ids']==s['split_matches']==s['class_matches']==902
                     and s['five_only']==s['unexpected_seven_only_common_source']==0 and s['seven_only']==124
                     and s['matched_test_ids']==90)
        status='PASS' if identity_ok and s['byte_matches']==902 and hist['status']=='MATCH' and (name!='whole' or frozen==FROZEN_SHA) else 'REVIEW'
        report['analyses'][name]={'status':status,'identity_and_partition_match':identity_ok,'expected_counts_match':expected_counts,
                                'five_counts':ac,'seven_counts':bc,'five_augmented_excluded':aa,'seven_augmented_excluded':ba,
                                'scan_issues':ai+bi,'historical_five_manifest':hist,'seven_path_label_inventory_sha256':frozen,
                                'seven_frozen_whole_inventory_match':frozen==FROZEN_SHA if name=='whole' else None,
                                'comparison':comp,'five_inventory':ar,'seven_inventory':br}
        print(json.dumps({'dataset':name,'status':status,'identity_and_partition_match':identity_ok,'historical_manifest':hist['status'],
                          'seven_frozen_whole_inventory_match':frozen==FROZEN_SHA if name=='whole' else None,**s},indent=2),flush=True)
    report['status']='PASS' if all(v['status']=='PASS' for v in report['analyses'].values()) else 'REVIEW'
    out.mkdir(parents=True,exist_ok=False)
    (out/'reconciliation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    summary={k:{x:y for x,y in v.items() if x not in ('comparison','five_inventory','seven_inventory')}|({'comparison':v['comparison']['summary']} if 'comparison' in v else {}) for k,v in report['analyses'].items()}
    (out/'summary.json').write_text(json.dumps({'status':report['status'],'analyses':summary},indent=2)+'\n')
    print('RECONCILIATION',report['status'],'; evidence:',out,flush=True)


if __name__=='__main__': main()
