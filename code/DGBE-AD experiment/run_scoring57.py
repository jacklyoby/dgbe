"""Screen, confirm and test scoring improvements with frozen ADBench splits."""
import sys
from pathlib import Path
OLD=Path(__file__).resolve().parent.parent/'DGBE-ADv0.16'
sys.path.insert(0,str(OLD))
import run_adbench57_full_guarded as prior
import scoring_train
import scoring_methods as methods
import numpy as np
import torch
import argparse,json,os,traceback
from statistics import mean,stdev
from dataclasses import asdict
io,full=prior.io,prior.full
HERE=Path(__file__).resolve().parent
ROOT=HERE/'Result/Scoring57'
HISTORY=prior.OUT/'ADBench57_FullGuarded_12methods_B30_S5_cap50000'
ORDER=['A10','A25','B75','B50']

def atomic_torch(path,value):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp);tmp.replace(path)
    torch.load(path,weights_only=False,map_location='cpu')

def load_bundle(path):
    return torch.load(path,weights_only=False,map_location='cpu')

def summary(rows,out):
    groups={}
    for r in rows: groups.setdefault((r['dataset'],r['method'],r['seed']),[]).append(r)
    seedrows=[dict(dataset=d,method=m,seed=s,**{k:mean(v[k] for v in rr) for k in prior.METRICS})
              for (d,m,s),rr in groups.items()]
    result=[]
    for d,m in sorted({(r['dataset'],r['method']) for r in seedrows}):
        rr=[r for r in seedrows if (r['dataset'],r['method'])==(d,m)]
        b={r['seed']:r for r in seedrows if r['dataset']==d and r['method']=='original'}
        dif=[r['auroc']-b[r['seed']]['auroc'] for r in rr]
        result.append(dict(dataset=d,method=m,**{k:mean(r[k] for r in rr) for k in prior.METRICS},
            std_auroc=stdev(r['auroc'] for r in rr),std_auprc=stdev(r['auprc'] for r in rr),
            delta_auroc=mean(dif),delta_auprc=mean(r['auprc']-b[r['seed']]['auprc'] for r in rr),
            seeds_improved=sum(x>1e-12 for x in dif),seeds_declined=sum(x< -1e-12 for x in dif)))
    macro={}
    for m in sorted({r['method'] for r in result}):
        rr=[r for r in result if r['method']==m]
        macro[m]={k:mean(r[k] for r in rr) for k in ('auroc','auprc','delta_auroc','delta_auprc')}
        macro[m].update(improved=sum(r['delta_auroc']>1e-12 for r in rr),declined=sum(r['delta_auroc']< -1e-12 for r in rr))
    io.csv_write(out/'runs.csv',rows,list(rows[0]))
    io.csv_write(out/'by_dataset.csv',result,list(result[0]))
    return macro,result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['screen','confirm','test'])
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    m=io.read(HISTORY/'manifest.json');config=full.TrainingConfig(**m['full_training'])
    protocol=m['source']['source_manifest']['protocol']
    old=io.latest_rows(HISTORY/'runs.jsonl')
    old.update({(r['method'],r['task_id'],r['seed']):r for r in io.read(HISTORY/'reused_runs.json')})
    assert len(old)==7260 and all(r['status']=='OK' for r in old.values())
    original_report=io.read(HISTORY/'comparison.json')
    assert original_report['full_first_or_tied']==11
    names=ORDER;seeds=[42,43];selection=None
    if args.stage=='confirm':
        if args.check and not (ROOT/'screen/screening.json').exists():
            print('confirm: up to 363 training tasks; run screening first to lock candidates.');return
        selection=io.read(ROOT/'screen/screening.json');names=selection['promoted'];seeds=[44,45,46]
    if args.stage=='test':
        if args.check and not (ROOT/'confirm/selection.json').exists():
            print('test: 605 checkpoint loads, 0 training tasks; run confirmation first.');return
        selection=io.read(ROOT/'confirm/selection.json');names=[] if selection['selected']=='original' else [selection['selected']]
        seeds=list(range(42,47))
    settings=dict(historical_manifest=io.digest(HISTORY/'manifest.json'),
        historical_runs=io.digest(HISTORY/'runs.jsonl'),reuse=io.digest(HISTORY/'reused_runs.json'),
        code={str(p):io.digest(p) for p in [Path(__file__),Path(methods.__file__),Path(scoring_train.__file__),
              full.FULL/'dgbe_ad/model.py',full.FULL/'dgbe_ad/training.py',full.FULL/'dgbe_ad/protocol.py',Path(io.__file__)]},
        configuration=m['full_training'],protocol=protocol,candidates=names,seeds=seeds,previous_selection=selection)
    preceding = 'screen' if args.stage=='confirm' else 'confirm' if args.stage=='test' else None
    if preceding and (ROOT/preceding/'manifest.json').exists():
        saved=io.read(ROOT/preceding/'manifest.json')
        for field in ('historical_manifest','historical_runs','reuse','code','configuration','protocol'):
            if saved[field]!=settings[field]:raise ValueError('Previous stage inputs changed: '+field)
    print(f'{args.stage}: 57 families, 121 subtasks, {len(seeds)} seeds, {121*len(seeds)} tasks; candidates={names}',flush=True)
    if args.check:
        print('CUDA ready:',torch.cuda.is_available())
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        for t in m['tasks']:
            stat=Path(t['path']).stat();inv=m['data_inventory'][t['task_id']]
            assert (stat.st_size,stat.st_mtime_ns)==(inv['bytes'],inv['mtime_ns'])
        print('CHECK passed; historical Full macro AUROC=',mean(d['means'][prior.METHOD]['auroc'] for d in original_report['datasets']))
        return
    torch.set_num_threads(2)
    out=ROOT/args.stage
    if args.stage=='confirm' and not names:
        with prior.previous.locked_directory(out,settings):
            io.save(out/'selection.json',dict(selected='original',macro={},eligible=[],reason='No screening candidate passed'))
        print('No promoted candidates; confirmation training skipped.');return
    if args.stage=='test' and not names:
        with prior.previous.locked_directory(out,settings):
            io.save(out/'comparison.json',dict(selected='original',count=11,fraction=11/57,target20=False,
                historical_result=original_report,reason='No candidate passed validation'))
        return
    with prior.previous.locked_directory(out,settings):
        temp=ROOT/'temp';temp.mkdir(parents=True,exist_ok=True)
        os.environ.update(TEMP=str(temp),TMP=str(temp))
        rows=[]
        for ti,t in enumerate(m['tasks']):
            for seed in seeds:
                key=(prior.METHOD,t['task_id'],seed)
                path=out/f'{ti:03d}_{seed}.json'
                if path.exists():
                    entry=io.read(path)
                    assert entry['scores_sha']==io.digest(out/entry['scores_file'])
                    assert entry['bundle_sha']==io.digest(ROOT/entry['bundle'])
                    rows.extend(entry['rows']);continue
                try:
                    data,yt,_,audit=io.prepare(t,seed,t['max_samples'],30)
                    full.check_pair(old[key],audit)
                    split=io.split_indices(io.load_data(t)[1],seed,t['max_samples'])
                    assert not set(split[0])&set(split[1]) and not set(split[0])&set(split[2])
                    bundlepath=ROOT/'models'/f'{ti:03d}_{seed}.pt'
                    if args.stage=='test':
                        phase='screen' if seed in [42,43] else 'confirm'
                        meta=io.read(ROOT/phase/f'{ti:03d}_{seed}.json')
                        if meta['bundle_sha']!=io.digest(bundlepath):raise ValueError('Checkpoint checksum mismatch')
                        bundle=load_bundle(bundlepath)
                        assert bundle['audit']==audit and bundle['code']==settings['code']
                    elif bundlepath.exists():
                        bundle=load_bundle(bundlepath)
                        assert bundle['audit']==audit and bundle['code']==settings['code']
                    else:
                        print(f'TRAIN {ti+1}/121 {t["task_id"]} seed={seed}',flush=True)
                        model,details=scoring_train.fit(data,seed,m['device'],protocol,config,.005)
                        z=methods.encode(model,data['xtr'],m['device'])
                        ref=methods.references(model,z,data['semi_y'],config)
                        model.encoder.cpu();model.energy.cpu()
                        bundle=dict(model=model,ref=ref,audit=audit,details=details,code=settings['code'])
                        bundlepath.parent.mkdir(parents=True,exist_ok=True);atomic_torch(bundlepath,bundle)
                    model=bundle['model'];model.encoder.to(m['device']);model.energy.to(m['device'])
                    x=data['query'] if args.stage=='test' else data['xv'];y=yt if args.stage=='test' else data['yv']
                    z=methods.encode(model,x,m['device']);scores=methods.score(model,z,bundle['ref'],names)
                    batch=[]
                    for name,values in scores.items():
                        batch.append(dict(dataset=t['dataset'],task_id=t['task_id'],seed=seed,method=name,
                            **io.score_metrics(y,values),fallback=bundle['ref']['fallback'],
                            historical_test_auroc=old[key]['auroc'],
                            historical_replay_error=io.score_metrics(y,values)['auroc']-old[key]['auroc'] if args.stage=='test' and name=='original' else None))
                    scorefile=f'{ti:03d}_{seed}.npz';tmp=out/(scorefile+'.tmp')
                    with tmp.open('wb') as h:np.savez_compressed(h,y=y,**scores)
                    tmp.replace(out/scorefile)
                    io.save(path,dict(rows=batch,scores_file=scorefile,scores_sha=io.digest(out/scorefile),
                        bundle=str(bundlepath.relative_to(ROOT)),bundle_sha=io.digest(bundlepath)))
                    rows.extend(batch)
                    print(f'DONE {t["task_id"]} seed={seed}',flush=True)
                    del model,bundle;torch.cuda.empty_cache()
                except Exception:
                    with (out/'errors.jsonl').open('a',encoding='utf8') as h:
                        h.write(json.dumps(dict(task=t['task_id'],seed=seed,error=traceback.format_exc()))+'\n')
                    raise
        macro,datasets=summary(rows,out)
        io.save(out/'summary.json',macro)
        if args.stage=='screen':
            promoted=[]
            for group in (ORDER[:2],ORDER[2:]):
                ok=[n for n in group if macro[n]['delta_auroc']>0 and macro[n]['delta_auprc']>=-.002]
                if ok:promoted.append(min(ok,key=lambda n:(-macro[n]['auroc'],-macro[n]['auprc'],ORDER.index(n))))
            io.save(out/'screening.json',dict(promoted=promoted,macro=macro,
                reasons={n:dict(auc_pass=macro[n]['delta_auroc']>0,ap_pass=macro[n]['delta_auprc']>=-.002) for n in names}))
        elif args.stage=='confirm':
            ok=[n for n in names if macro[n]['delta_auroc']>=.001 and macro[n]['delta_auprc']>=-.002 and macro[n]['improved']>macro[n]['declined']]
            chosen=min(ok,key=lambda n:(-macro[n]['auroc'],-macro[n]['auprc'],ORDER.index(n))) if ok else 'original'
            io.save(out/'selection.json',dict(selected=chosen,macro=macro,eligible=ok,
                reasons={n:dict(auc_pass=macro[n]['delta_auroc']>=.001,
                               ap_pass=macro[n]['delta_auprc']>=-.002,
                               coverage_pass=macro[n]['improved']>macro[n]['declined']) for n in names}))
        else:
            chosen=selection['selected'];detail=[]
            for d in original_report['datasets']:
                n=d['dataset'];candidate=next(r for r in datasets if r['dataset']==n and r['method']==chosen)
                base=next(r for r in datasets if r['dataset']==n and r['method']=='original')
                vals={k:v['auroc'] for k,v in d['means'].items() if k!=prior.METHOD}
                best=max(vals.values());gap=candidate['auroc']-best
                detail.append(dict(dataset=n,auroc=candidate['auroc'],auprc=candidate['auprc'],original_auroc=base['auroc'],
                    best_baseline_auroc=best,best_baselines=[k for k,v in vals.items() if best-v<=1e-12],gap=gap,
                    historical_original_auroc=d['means'][prior.METHOD]['auroc'],
                    replay_error=base['auroc']-d['means'][prior.METHOD]['auroc'],
                    rank=1+sum(v>candidate['auroc']+1e-12 for v in vals.values()),sole=gap>1e-12,tied=abs(gap)<=1e-12))
            wins={d['dataset'] for d in detail if d['sole'] or d['tied']}
            before=set(original_report['full_leading_datasets'])
            io.save(out/'comparison.json',dict(selected=chosen,count=len(wins),fraction=len(wins)/57,target20=len(wins)>=20,
                sole=[d['dataset'] for d in detail if d['sole']],tied=[d['dataset'] for d in detail if d['tied']],
                gained=sorted(wins-before),lost=sorted(before-wins),retained=sorted(before&wins),datasets=detail))

if __name__=='__main__':main()
