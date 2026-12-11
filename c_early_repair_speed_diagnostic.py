"""Isolate early repair changes and screen promising variants on fresh TSP400 maps."""
from collections import Counter
from pathlib import Path
import msvcrt
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import c_four_arm_speed_rescreen as previous

p = previous.p
OUT = previous.OUT.with_name('20261208_前期换边机制_零API速度诊断')
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
DESIGN = Path(__file__).with_name('实验流程设计_前期换边机制零API速度诊断_20261208.txt')
VARIANTS = {'one_repair': {'repair_steps': 1},
            'pairs_128': {'pairs_per_repair': 128},
            'pairs_512': {'pairs_per_repair': 512}}


def historical_breakdown(speed):
    raw=previous.SOURCE/'holdout'/'raw'
    trials=[]
    for file in sorted(raw.glob(f'*_{speed}.json')):
        result=p.read(file)['row']['result']
        assert result['hit']
        hit=result['hit_event']
        repairs=[r for r in result['repairs'] if r['seconds']<=hit['seconds']]
        trials.append({'file':str(file),'sha256':p.sha(file),'hit':hit['seconds'],
                       'source':hit['source'],'hit_iteration':hit['iteration'],
                       'repair_seconds':sum(r['duration'] for r in repairs),
                       'selection_seconds':sum(r['selection_seconds'] for r in repairs)})
    assert len(trials)==48
    return {'trials':trials,'hit_sources':dict(Counter(r['source'] for r in trials)),
            'means':{k:float(np.mean([r[k] for r in trials]))
                     for k in ('hit','repair_seconds','selection_seconds','hit_iteration')}}


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    prior=p.read(previous.PLAN)
    p.base.timing.verify(prior)
    assert p.read(previous.STATE)['status']=='completed'
    speed=prior['rescreen_controls']['speed']
    starting=prior['configs'][speed]
    assert starting['repair_steps']==2 and starting['pairs_per_repair']==256 and not starting.get('refine_at')
    historical=OUT/'history_breakdown.json'
    p.write(historical,historical_breakdown(speed))
    sizes={'diagnostic1':1,**{f'screen{i}':1 for i in range(1,4)},**{f'holdout{i}':1 for i in range(1,7)}}
    maps=p.base.timing.datasets(DATA,sizes,10126120800)
    with np.load(DATA,allow_pickle=False) as archive:
        hashes={cid:p.base.fingerprint(archive[cid]) for cid in archive.files}
    fresh=set(hashes.values())
    assert len(fresh)==len(hashes)==40
    paths={x.resolve() for x in OUT.parent.rglob('*.npz')}
    paths.update(x.resolve() for x in (p.runner.HERE/'runs').rglob('*.npz'))
    for file in sorted(paths-{DATA.resolve()}):
        with np.load(file,allow_pickle=False) as archive:
            for cid in archive.files:
                try:
                    points=archive[cid]
                except ValueError:
                    continue
                if points.shape[-2:]==(400,2) and points.dtype.kind in 'fiu':
                    assert not any(p.base.fingerprint(row) in fresh for row in points.reshape(-1,400,2)), file
    rng=random.Random(2186120801)
    for batch, cases in enumerate(maps.values()):
        assert sorted(c['dist'] for c in cases)==sorted(p.base.DIST)
        rng.shuffle(cases)
        for i,case in enumerate(cases):
            case['coordinate_seed']=case.pop('seed')+3000000000
            case['coordinate_sha256']=hashes[case['id']]
            case['solver_seeds']=[2186120900+100*batch+2*i+k for k in range(2)]
    files=[Path(__file__),DESIGN,DATA,historical,previous.PLAN,previous.OUT/'summary.json']
    plan={**prior,'files':{**prior['files'],**{str(f):p.sha(f) for f in files}},'maps':maps,
          'configs':{**prior['configs'],**{cid:{**starting,**override} for cid,override in VARIANTS.items()}},
          'baseline_old_pick':speed,'bootstrap_seed':2186120812,'bootstrap_draws':20000,
          'diagnostic_gates':{'max_shortlist':2,'min_speed_saving':.03,
                              'max_quality_loss_pp':.25,'max_hit_loss':.05,'min_positive_families':2},
          'diagnostic_variants':list(VARIANTS),'api_calls':0}
    p.write(PLAN,plan)
    return plan


stop=p.bind(p.stop,OUT=OUT)


class Measurements(previous.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=p.trajectory, stopped=stop)


def fixed_checks(archive,aco,plan):
    path=OUT/'fixed_iteration_checks.json'
    if path.exists():
        assert p.read(path)['protocol_sha256']==p.sha(PLAN)
        return
    speed=plan['rescreen_controls']['speed']
    ids=[speed,*plan['diagnostic_variants']]
    checks=[]
    for case in plan['maps']['diagnostic1']:
        points=archive[case['id']]
        assert p.base.fingerprint(points)==case['coordinate_sha256']
        for seed in case['solver_seeds']:
            raw=None
            for cid in ids:
                stop()
                result=p.trajectory(points,seed,plan['configs'][cid],aco,{'baseline':1.,'target':0.},plan,fixed=24)
                assert len(result['trace'])==24 and result['algorithm_error'] is None
                trace=p.overhead.without_times(result['trace'])
                if raw is None:
                    raw=trace
                else:
                    assert raw==trace
                assert all(x['evaluated']==plan['configs'][cid]['pairs_per_repair'] for x in result['repairs'])
                checks.append({'map':case['id'],'seed':seed,'id':cid,'raw_trajectory_parity':True,
                               'repair_attempts':len(result['repairs']),'events':len(result['events'])})
    p.write(path,{'protocol_sha256':p.sha(PLAN),'checks':checks})


def evaluate(stage,meter,plan,ids):
    # Reuse the paired measurement, calibration and atomic per-seed export.
    rows,cases=p.bind(previous.evaluate,OUT=OUT,STATE=STATE)(stage,meter,plan,ids)
    stats=previous.summarize(rows,cases,plan,ids,stage=='holdout')
    mechanisms={}
    folder=OUT/stage/'raw'
    for cid in ids:
        trials=[]
        for file in sorted(folder.glob(f'*_{cid}.json')):
            result=p.read(file)['row']['result']
            hit=result['hit_event']
            up_to_hit=[r for r in result['repairs'] if r['seconds']<=result['hit_seconds']]
            trials.append({'source':hit['source'] if hit else 'miss',
                           'hit_iteration':hit['iteration'] if hit else None,
                           'repair_seconds':sum(r['duration'] for r in up_to_hit),
                           'repairs':len(up_to_hit)})
        assert len(trials)==len(cases)*2
        hit_iterations=[row['hit_iteration'] for row in trials if row['hit_iteration'] is not None]
        mechanisms[cid]={'first_hit_sources':dict(Counter(row['source'] for row in trials)),
                         'mean_first_hit_iteration':float(np.mean(hit_iterations)) if hit_iterations else None,
                         'mean_repair_seconds_before_hit':float(np.mean([row['repair_seconds'] for row in trials])),
                         'mean_repair_attempts_before_hit':float(np.mean([row['repairs'] for row in trials]))}
    stats['mechanisms']=mechanisms
    p.write(OUT/f'{stage}_summary.json',stats)
    return stats


def freeze(name, payload):
    file=OUT/f'frozen_{name}.json'
    if file.exists():
        assert p.read(file)==payload
    else:
        p.write(file,payload)


def run(plan):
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
    controls=list(plan['rescreen_controls'].values())
    with np.load(DATA,allow_pickle=False) as archive:
        fixed_checks(archive,aco,plan)
        print('Fixed-iteration construction parity passed on all four distributions.',flush=True)
        meter=Measurements(archive,plan,solve,aco,models)
        diagnostic=evaluate('diagnostic',meter,plan,controls+plan['diagnostic_variants'])
        candidates=[]
        thresholds=plan['diagnostic_gates']
        for cid in diagnostic['speed_rank']:
            r=diagnostic['results'][cid]
            if not r.get('invalid') and r['saving']>=thresholds['min_speed_saving'] and (
                    r['quality_loss_pp']['estimate']<=thresholds['max_quality_loss_pp'] and
                    r['hit_loss']<=thresholds['max_hit_loss'] and
                    sum(x['saving']>0 for x in r['per_distribution'].values())>=thresholds['min_positive_families']):
                candidates.append(cid)
        candidates=candidates[:thresholds['max_shortlist']]
        freeze('screen',{'ids':candidates,'diagnostic_sha256':p.sha(OUT/'diagnostic_summary.json'),'protocol_sha256':p.sha(PLAN)})
        screen=holdout=None
        winner=None
        if candidates:
            print(f'{len(candidates)} diagnostic candidates frozen; opening 12 new TSP400 maps.',flush=True)
            screen=evaluate('screen',meter,plan,controls+candidates)
            winner=next((cid for cid in screen['speed_rank'] if screen['results'][cid]['passed']),None)
            freeze('holdout',{'id':winner,'screen_sha256':p.sha(OUT/'screen_summary.json'),'protocol_sha256':p.sha(PLAN)})
            if winner:
                print('Opening 24 independent TSP400 maps for frozen speed candidate.',flush=True)
                holdout=evaluate('holdout',meter,plan,controls+[winner])
    confirmed=bool(holdout and holdout['results'][winner]['passed'])
    p.write(OUT/'summary.json',{'diagnostic':diagnostic,'screen':screen,'holdout':holdout,
                                'screen_candidates':candidates,'winner':winner,'confirmed':confirmed,'api_calls':0})
    p.write(STATE,{'status':'completed','stage':'holdout' if holdout else 'screen' if screen else 'diagnostic',
                   'confirmed':confirmed,'api_calls':0})


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE,{'status':'running','stage':'preparation','api_calls':0})
            plan=prepare()
            print(f'Frozen early-repair experiment. Power: {p.segmented.power_status()}',flush=True)
            run(plan)
        except InterruptedError as exc:
            p.write(STATE,{**p.read(STATE),'status':'paused','reason':str(exc)})
            print(f'Paused: {exc}',flush=True)
        except Exception as exc:
            p.write(STATE,{**p.read(STATE),'status':'error','reason':str(exc)})
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()