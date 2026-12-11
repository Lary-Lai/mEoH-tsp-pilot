"""Freeze a common reference panel after comparing accelerated quality and speed candidates."""
from collections import defaultdict
import msvcrt
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import c_fused_near_two_candidate_confirmation as prior

fused,p=prior.fused,prior.p
OUT=prior.OUT.with_name('20261209_统一加速实现_四参照对照')
PLAN,DATA,STATE=(OUT/k for k in ('protocol.json','cases.npz','state.json'))
stop=p.bind(p.stop,OUT=OUT)


class Measurements(fused.Measurements):
    timed_block=p.bind(p.pilot.Measurements.block,trajectory=fused.trajectory,stopped=stop)


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    plan=p.read(prior.PLAN)
    p.base.timing.verify(plan)
    assert p.read(prior.STATE)['status']=='completed'
    summary=p.read(prior.OUT/'summary.json')
    assert summary['protocol_sha256']==p.sha(prior.PLAN)
    speed_alt,main_speed='speed_fused_near','previous_speed_nominee_fused_near'
    assert set(summary['confirmed_candidates'])=={speed_alt,main_speed}
    quality_original,quality_fused=plan['transfer_pairs']['quality']
    assert plan['configs'][quality_fused]=={**plan['configs'][quality_original],'fused_near':True}
    roles={'preferred_speed':main_speed,'secondary_speed':speed_alt,
           'quality_fallback_only':quality_original,'quality_fused':quality_fused}
    maps=p.base.timing.datasets(DATA,{f'panel{i}':1 for i in range(1,4)},10526120900)
    with np.load(DATA,allow_pickle=False) as archive:
        hashes={cid:p.base.fingerprint(archive[cid]) for cid in archive.files}
    fresh=set(hashes.values())
    assert len(fresh)==len(hashes)==12
    history={path.resolve() for path in OUT.parent.rglob('*.npz')}
    history.update(path.resolve() for path in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(history-{DATA.resolve()}):
        with np.load(path,allow_pickle=False) as archive:
            for cid in archive.files:
                try:
                    points=archive[cid]
                except ValueError:
                    continue
                if points.shape[-2:]==(400,2) and points.dtype.kind in 'fiu':
                    assert not any(p.base.fingerprint(row) in fresh for row in points.reshape(-1,400,2)),path
    rng=random.Random(2246120901)
    for i,cases in enumerate(maps.values()):
        assert sorted(case['dist'] for case in cases)==sorted(p.base.DIST)
        rng.shuffle(cases)
        for j,case in enumerate(cases):
            case['coordinate_seed']=case.pop('seed')+3000000000
            case['coordinate_sha256']=hashes[case['id']]
            case['solver_seeds']=[2246121000+100*i+2*j+k for k in range(2)]
    files=(Path(__file__),DATA,prior.PLAN,prior.OUT/'summary.json')
    plan={**plan,'files':{**plan['files'],**{str(f):p.sha(f) for f in files}},
          'maps':maps,'panel_roles':roles,'bootstrap_seed':2246120912,'bootstrap_draws':20000,
          'min_material_quality_gain_pp':.25,'max_hit_loss':.05,
          'selection_rule':{'speed':'Prefer 0a75 unless paired interval confirms faster f34.',
                            'quality':'Use the speed reference unless another configuration demonstrates a 0.25 pp point gain with a positive paired interval and hit-rate guard.'},
          'api_calls':0}
    p.write(PLAN,plan)
    return plan


def summarise(rows,cases,plan):
    roles=plan['panel_roles']
    ids=list(roles.values())
    scores=p.pilot.metrics(rows,ids)
    assert all(p.pilot.valid(scores[cid]) for cid in ids)
    groups=defaultdict(list)
    for row in rows:
        groups[row['candidate'],row['map']].append(row)
    assert len(groups)==len(ids)*len(cases) and all(len(v)==2 for v in groups.values())
    values={cid:{key:np.array([np.mean([r[key] for r in groups[cid,c['id']]]) for c in cases])
                 for key in ('Q','T','H')} for cid in ids}
    draws=p.base.bootstrap(cases,plan)

    def paired(cid,ref):
        x,y=values[cid],values[ref]
        time=p.runner.stats(x['T'],draws,y['T'])
        quality=p.runner.stats(y['Q']-x['Q'],draws)
        hit=float((x['H']-y['H']).mean())
        detail={}
        for dist in p.base.DIST:
            ix=np.array([c['dist']==dist for c in cases])
            detail[dist]={'quality_gain_pp':float((y['Q'][ix]-x['Q'][ix]).mean()),
                          'speed_saving':float(1-x['T'][ix].mean()/y['T'][ix].mean()),
                          'hit_change':float((x['H'][ix]-y['H'][ix]).mean())}
        return {'time_ratio':time,'quality_gain_pp':quality,'hit_change':hit,'per_distribution':detail}

    primary,secondary=roles['preferred_speed'],roles['secondary_speed']
    direct_speed=paired(secondary,primary)
    speed=secondary if direct_speed['time_ratio']['ci95'][1]<1 and (
        direct_speed['hit_change']>=-plan['max_hit_loss']) else primary
    direct={cid:paired(cid,speed) for cid in ids if cid!=speed}
    qualified={cid for cid,r in direct.items()
               if r['quality_gain_pp']['estimate']>=plan['min_material_quality_gain_pp']
               and r['quality_gain_pp']['ci95'][0]>0 and r['hit_change']>=-plan['max_hit_loss']}
    quality=min(qualified,key=lambda cid:(scores[cid]['Q'],scores[cid]['T'],cid)) if qualified else speed
    implementation=paired(roles['quality_fused'],roles['quality_fallback_only'])
    return {'scores':scores,'comparisons_vs_selected_speed':direct,'two_speed_versions':direct_speed,
            'quality_implementation_pair':implementation,'quality_ref':quality,'speed_ref':speed,
            'quality_role_shared':quality==speed,'measurements':len(rows),'api_calls':0}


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
    ids=list(plan['panel_roles'].values())
    evaluate=p.bind(prior.rescreen.evaluate,OUT=OUT,STATE=STATE)
    with np.load(DATA,allow_pickle=False) as archive:
        meter=Measurements(archive,plan,solve,aco,models)
        rows,cases=evaluate('panel',meter,plan,ids)
    result=summarise(rows,cases,plan)
    assert result['measurements']==96
    result['protocol_sha256']=p.sha(PLAN)
    p.write(OUT/'summary.json',result)
    freeze={'rules':plan['selection_rule'],'source_summary_sha256':p.sha(OUT/'summary.json'),
            'source_protocol_sha256':p.sha(PLAN),'speed':result['speed_ref'],'quality':result['quality_ref'],
            'common_seed_pool':[cid for cid in ids if plan['configs'][cid].get('fused_near')],
            'configs':{cid:plan['configs'][cid] for cid in ids}}
    lockfile=OUT/'frozen_references.json'
    if lockfile.exists():
        assert p.read(lockfile)==freeze
    else:
        p.write(lockfile,freeze)
    p.write(STATE,{'status':'completed','stage':'panel','measurements':96,'api_calls':0})
    print('Reference panel complete.',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE,{'status':'running','stage':'preparation','api_calls':0})
            plan=prepare()
            print(f'Frozen four-reference panel. Power: {p.segmented.power_status()}',flush=True)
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