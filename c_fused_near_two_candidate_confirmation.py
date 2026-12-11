"""Freeze two near-kernel candidates and compare them on new screening and confirmation maps."""
from collections import defaultdict
from pathlib import Path
import msvcrt
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import c_fused_near_mask_diagnostic as fused

p=fused.p
rescreen=fused.transfer.rescreen
OUT=fused.OUT.with_name('20261208_两种近邻合并版_筛选与独立确认')
PLAN,DATA,STATE=(OUT/k for k in ('protocol.json','cases.npz','state.json'))
DESIGN=Path(__file__).with_name('实验流程设计_两种近邻合并版独立确认_20261208.txt')
stop=p.bind(p.stop,OUT=OUT)


class Measurements(fused.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block,trajectory=fused.trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    source=p.read(fused.PLAN)
    p.base.timing.verify(source)
    assert p.read(fused.STATE)['status']=='completed'
    old=p.read(fused.OUT/'summary.json')
    parity=fused.OUT/'fixed_iteration_checks.json'
    assert p.read(parity)['protocol_sha256']==p.sha(fused.PLAN)
    assert len(p.read(parity)['pairs'])==24
    parents={}
    for role in ('speed','previous_speed_nominee'):
        prior,cid=source['transfer_pairs'][role]
        assert old['pair_effects'][role]['passed']
        assert source['configs'][cid]=={**source['configs'][prior],'fused_near':True}
        parents[cid]=prior
    reference=fused.transfer.PLAN
    original=p.read(reference)['transfer_pairs']
    controls={'original_f34':original['speed'][0],
              'fallback_f34':source['transfer_pairs']['speed'][0],
              'fallback_0a75':source['transfer_pairs']['previous_speed_nominee'][0],
              'quality':source['transfer_pairs']['quality'][0]}
    nomination=OUT/'frozen_candidates.json'
    freeze={'parents':parents,'controls':controls,
            'configs':{cid:source['configs'][cid] for cid in parents},
            'source_protocol_sha256':p.sha(fused.PLAN),'kernel_sha256':p.sha(fused.DLL)}
    if nomination.exists():
        assert p.read(nomination)==freeze
    else:
        p.write(nomination,freeze)

    partitions={**{f'screen{i}':1 for i in range(1,4)}, **{f'holdout{i}':1 for i in range(1,7)}}
    maps=p.base.timing.datasets(DATA,partitions,10426120800)
    with np.load(DATA,allow_pickle=False) as archive:
        hashes={cid:p.base.fingerprint(archive[cid]) for cid in archive.files}
    fresh=set(hashes.values())
    assert len(fresh)==len(hashes)==36
    history={file.resolve() for file in OUT.parent.rglob('*.npz')}
    history.update(file.resolve() for file in (p.runner.HERE/'runs').rglob('*.npz'))
    for file in sorted(history-{DATA.resolve()}):
        with np.load(file,allow_pickle=False) as archive:
            for cid in archive.files:
                try:
                    points=archive[cid]
                except ValueError:
                    continue
                if points.shape[-2:]==(400,2) and points.dtype.kind in 'fiu':
                    assert not any(p.base.fingerprint(row) in fresh for row in points.reshape(-1,400,2)),file
    rng=random.Random(2236120801)
    for i,cases in enumerate(maps.values()):
        assert sorted(c['dist'] for c in cases)==sorted(p.base.DIST)
        rng.shuffle(cases)
        for j,case in enumerate(cases):
            case['coordinate_seed']=case.pop('seed')+3000000000
            case['coordinate_sha256']=hashes[case['id']]
            case['solver_seeds']=[2236120900+100*i+2*j+k for k in range(2)]
    locked=[Path(__file__),DESIGN,DATA,nomination,parity,fused.PLAN,fused.OUT/'summary.json',reference]
    plan={**source,'files':{**source['files'],**{str(f):p.sha(f) for f in locked}},
          'maps':maps,'frozen_parents':parents,'confirmation_controls':controls,
          'bootstrap_seed':2236120812,'api_calls':0}
    p.write(PLAN,plan)
    return plan


def assess(rows,cases,plan,independent):
    controls=list(plan['confirmation_controls'].values())
    candidates=plan['frozen_parents']
    ids=[*controls,*candidates]
    scores=p.pilot.metrics(rows,ids)
    assert all(p.pilot.valid(scores[cid]) for cid in controls)
    grouped=defaultdict(list)
    for row in rows:
        grouped[row['candidate'],row['map']].append(row)
    assert len(grouped)==len(ids)*len(cases) and all(len(v)==2 for v in grouped.values())
    values={cid:{key:np.array([np.mean([r[key] for r in grouped[cid,c['id']]]) for c in cases])
                 for key in ('Q','T','H')} for cid in ids if p.pilot.valid(scores[cid])}
    draws=p.base.bootstrap(cases,plan)
    ref=plan['confirmation_controls']['original_f34']
    limits=plan['transfer_gates']
    ranked=sorted(values,key=lambda c:(scores[c]['T'],scores[c]['Q'],c))
    results={}
    for cid,parent in candidates.items():
        if cid not in values:
            results[cid]={'passed':False,'invalid':True}
            continue
        x,y=values[cid],values[ref]
        against={c:p.runner.stats(x['T'],draws,values[c]['T']) for c in controls}
        q=p.runner.stats(x['Q']-y['Q'],draws)
        q_parent=p.runner.stats(x['Q']-values[parent]['Q'],draws)
        hit=float((y['H']-x['H']).mean())
        categories={}
        for dist in p.base.DIST:
            i=np.array([c['dist']==dist for c in cases])
            categories[dist]={'saving_vs_f34':float(1-x['T'][i].mean()/y['T'][i].mean()),
                              'quality_loss_pp_vs_f34':float((x['Q'][i]-y['Q'][i]).mean()),
                              'quality_loss_pp_vs_parent':float((x['Q'][i]-values[parent]['Q'][i]).mean()),
                              'hit_loss':float((y['H'][i]-x['H'][i]).mean())}
        guards=(q['estimate']<=limits['q_loss_pp'] and hit<=limits['hit_loss'] and
                all(r['quality_loss_pp_vs_f34']<=limits['q_loss_pp'] and
                    r['saving_vs_f34']>=-limits['max_family_slowdown'] for r in categories.values()))
        directional=sum(r['saving_vs_f34']>0 for r in categories.values())
        saving=1-against[ref]['estimate']
        faster=all(r['estimate']<1 for r in against.values())
        interval=faster and all(r['ci95'][1]<1 for r in against.values())
        passed=(saving>=limits['global_speed_saving'] and guards and
                directional>=limits['positive_families'] and faster and (interval or not independent))
        results[cid]={'saving_vs_original_f34':saving,'saving_vs_own_parent':1-against[parent]['estimate'],
                      'time_ratios_vs_controls':against,'quality_loss_pp_vs_f34':q,
                      'quality_loss_pp_vs_parent':q_parent,'hit_loss':hit,'per_distribution':categories,
                      'positive_distributions':directional,'guards':guards,'passed':bool(passed)}
    differences=None
    left,right=candidates
    if left in values and right in values:
        differences={'numerator':right,'denominator':left,
                     'time_ratio':p.runner.stats(values[right]['T'],draws,values[left]['T']),
                     'quality_difference_pp':p.runner.stats(values[right]['Q']-values[left]['Q'],draws)}
    return {'scores':scores,'results':results,'speed_rank':ranked,'candidate_comparison':differences,
            'measurements':len(rows),'maps':len(cases),'api_calls':0}


def run(plan):
    fused.move_class=fused.fused_moves()
    p.search.OUT,p.search.PLAN=OUT,PLAN
    p.segmented.POLICY=PLAN
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    stop()
    engine=p.base.previous.engine
    engine.source=lambda cid:Path(plan['references'][cid])
    solve,aco=p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models={cid:engine.model(cid) for cid in plan['references']}
    ids=[*plan['confirmation_controls'].values(),*plan['frozen_parents']]
    evaluate=p.bind(rescreen.evaluate,OUT=OUT,STATE=STATE)
    with np.load(DATA,allow_pickle=False) as archive:
        meter=Measurements(archive,plan,solve,aco,models)
        screen=assess(*evaluate('screen',meter,plan,ids),plan,False)
        p.write(OUT/'screen_summary.json',screen)
        shortlist=[cid for cid in screen['speed_rank'] if screen['results'].get(cid,{}).get('passed')]
        frozen={'protocol_sha256':p.sha(PLAN),'screen_sha256':p.sha(OUT/'screen_summary.json'),
                'predeclared_confirmation_ids':list(plan['frozen_parents']),
                'screen_pass':shortlist,'screen_preferred':shortlist[0] if shortlist else None}
        receipt=OUT/'screen_closed.json'
        if receipt.exists():
            assert p.read(receipt)==frozen
        else:
            p.write(receipt,frozen)
        print(f'Screen closed. {len(shortlist)}/2 passed; opening 24 untouched maps.',flush=True)
        holdout=assess(*evaluate('holdout',meter,plan,ids),plan,True)
    confirmed=[cid for cid in shortlist if holdout['results'][cid]['passed']]
    result={'protocol_sha256':p.sha(PLAN),'screen':screen,'holdout':holdout,'screen_selection':frozen,
            'confirmed_candidates':confirmed,'api_calls':0}
    p.write(OUT/'summary.json',result)
    p.write(STATE,{'status':'completed','stage':'holdout','confirmed_candidates':confirmed,'api_calls':0})
    print('Both frozen fused-near candidates independently evaluated.',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE,{'status':'running','stage':'preparation','api_calls':0})
            plan=prepare()
            print(f'Two fused candidates and 36 new maps frozen. Power: {p.segmented.power_status()}',flush=True)
            run(plan)
        except InterruptedError as e:
            p.write(STATE,{**p.read(STATE),'status':'paused','reason':str(e)})
            print(f'Paused: {e}',flush=True)
        except Exception as e:
            p.write(STATE,{**p.read(STATE),'status':'error','reason':str(e)})
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()