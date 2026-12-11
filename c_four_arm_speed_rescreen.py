"""Retest existing EoH candidates on balanced new maps without any model calls."""
from collections import defaultdict
from pathlib import Path
import msvcrt
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import c_four_arm_endpoint_eoh as online

p = online.p
SOURCE = online.ROOT / 'online'
OUT = online.ROOT.parent / '20261208_四组EoH历史候选_零API跨分布重筛'
PLAN, DATA, STATE = (OUT / name for name in ('protocol.json', 'cases.npz', 'state.json'))
DESIGN = Path(__file__).with_name('实验流程设计_四组EoH历史候选零API重筛_20261208.txt')


def structure(spec):
    return (spec.get('refine_at'), spec['amount'], spec['repair_steps'], spec['pairs_per_repair'])


def shortlist(source_plan, old_finalists, histories):
    speed = source_plan['seed_ids'][1]
    frozen_ids = set(old_finalists['configs']) | set(source_plan['seed_ids'])
    observed = defaultdict(list)
    specs = {}
    for rep, history in histories.items():
        scores = history['scores']
        reference = scores[speed]
        for cid in sorted({cid for row in history['ledger'] for cid in row.values() if cid} - frozen_ids):
            score = scores[cid]
            if not p.pilot.valid(score):
                continue
            spec = history['configs'][cid]
            assert p.pilot.identifier(spec) == cid and specs.setdefault(cid, spec) == spec
            observed[cid].append({'repeat': rep, 'saving': 1-score['T']/reference['T'],
                                  'loss_pp': score['Q']-reference['Q'], 'hit_loss': reference['H']-score['H'],
                                  'arms': sorted({arm for row in history['ledger'] for arm in row if row[arm]==cid})})
    qualifies = {cid: v for cid,v in observed.items()
                 if min(r['saving'] for r in v)>0 and max(r['loss_pp'] for r in v)<=.25
                 and max(r['hit_loss'] for r in v)<=.05}
    mean_gain = {cid:float(np.mean([r['saving'] for r in v])) for cid,v in qualifies.items()}
    ranked = sorted(mean_gain, key=lambda cid:(-mean_gain[cid], cid))
    picks = {}
    used = set()

    def pick(label, condition):
        chosen = next((cid for cid in ranked if structure(specs[cid]) not in used and condition(specs[cid])), None)
        if chosen is None:
            raise RuntimeError(f'No eligible configuration for {label}')
        used.add(structure(specs[chosen]))
        picks[chosen] = {'seat':label, 'spec':specs[chosen], 'mean_old_development_saving':mean_gain[chosen],
                         'development':qualifies[chosen]}

    pick('best_old_development', lambda spec: True)
    pick('no_late_refinement_1', lambda spec: not spec.get('refine_at'))
    pick('no_late_refinement_2', lambda spec: not spec.get('refine_at'))
    pick('lighter_regular_repair', lambda spec: spec['repair_steps']==1 or spec['pairs_per_repair']==128)
    pick('narrower_neighbors', lambda spec: spec['amount']<24)
    pick('remaining_distinct', lambda spec: True)
    assert len(picks)==len(used)==6
    return picks, len(qualifies), ranked[0]


def prepare():
    if PLAN.exists():
        plan = p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    assert p.read(SOURCE/'state.json')['status']=='completed'
    source_plan = p.read(SOURCE/'protocol.json')
    p.base.timing.verify(source_plan)
    old_finalists = p.read(SOURCE/'frozen_finalists.json')
    previous = p.read(SOURCE/'summary.json')
    assert p.sha(SOURCE/'protocol.json')==old_finalists['protocol_sha256']==previous['protocol_sha256']
    histories = {f'pair{i}':p.read(SOURCE/f'pair{i}'/'development.json') for i in range(1,5)}
    assert sum(len(d['ledger']) for d in histories.values())==64
    picks, eligible, old_rank = shortlist(source_plan,old_finalists,histories)
    old_speed = min((d['speed'] for r in old_finalists['groups'].values() for d in r.values()
                     if d['speed'] and p.pilot.valid(previous['scores'][d['speed']])),
                    key=lambda cid:(previous['scores'][cid]['T'], cid))
    quality,speed = source_plan['seed_ids']
    controls = {'quality':quality,'speed':speed,'previous_speed_nominee':old_speed}
    nomination = OUT/'frozen_shortlist.json'
    selection = {'picks':picks, 'eligible_pool':eligible, 'best_old_development':old_rank,
                 'controls':controls, 'source_protocol_sha256':p.sha(SOURCE/'protocol.json'),
                 'original_nominees_excluded':len(old_finalists['configs'])}
    if nomination.exists():
        assert p.read(nomination)==selection
    else:
        p.write(nomination,selection)

    sizes = {**{f'screen{i}':1 for i in range(1,4)}, **{f'holdout{i}':1 for i in range(1,7)}}
    maps = p.base.timing.datasets(DATA,sizes,10026120800)
    with np.load(DATA,allow_pickle=False) as archive:
        hashes = {cid:p.base.fingerprint(archive[cid]) for cid in archive.files}
    fresh = set(hashes.values())
    assert len(fresh)==len(hashes)==36
    archives = {x.resolve() for x in OUT.parent.rglob('*.npz')}
    archives.update(x.resolve() for x in (p.runner.HERE/'runs').rglob('*.npz'))
    for path in sorted(archives-{DATA.resolve()}):
        with np.load(path,allow_pickle=False) as archive:
            for cid in archive.files:
                try:
                    points = archive[cid]
                except ValueError:
                    continue
                if points.shape[-2:]==(400,2) and points.dtype.kind in 'fiu':
                    assert not any(p.base.fingerprint(row) in fresh for row in points.reshape(-1,400,2)), path
    rng = random.Random(2176120800)
    for batch,cases in enumerate(maps.values()):
        assert sorted(c['dist'] for c in cases)==sorted(p.base.DIST)
        rng.shuffle(cases)
        for pos,case in enumerate(cases):
            case['coordinate_seed']=case.pop('seed')+3000000000
            case['coordinate_sha256']=hashes[case['id']]
            case['solver_seeds']=[2176120900+100*batch+2*pos+k for k in range(2)]
    configs = {**source_plan['configs'],old_speed:old_finalists['configs'][old_speed],
               **{cid:r['spec'] for cid,r in picks.items()}}
    locked = [Path(__file__),DESIGN,DATA,nomination,SOURCE/'protocol.json',SOURCE/'summary.json',
              SOURCE/'frozen_finalists.json',*[SOURCE/rep/'development.json' for rep in histories]]
    plan = {**source_plan,'files':{**source_plan['files'],**{str(f):p.sha(f) for f in locked}},
            'maps':maps,'rescreen_controls':controls,'configs':configs,'rescreen_ids':list(picks),
            'baseline_old_pick':old_rank,'bootstrap_seed':2176120812,'bootstrap_draws':20000,
            'rescreen_gates':{'saving':.10,'quality_loss_pp':.25,'hit_loss':.05,
                              'min_positive_distributions':3,'max_distribution_slowdown':.10},
            'api_calls':0}
    p.write(PLAN,plan)
    return plan


class Measurements(online.Measurements):
    timed_block = p.bind(p.pilot.Measurements.block, trajectory=p.trajectory,
                         stopped=p.bind(p.stop, OUT=OUT))


def evaluate(stage, meter, plan, ids):
    records = {cid:[] for cid in ids}
    cases = []
    folder = OUT/stage
    for i, batch in enumerate(k for k in plan['maps'] if k.startswith(stage)):
        group=plan['maps'][batch]
        p.write(STATE,{'status':'running','stage':stage,'completed_batches':i,'api_calls':0})
        batch_rows = meter.evaluate(folder,group,ids,plan['configs'],8*i)
        for cid in ids:
            records[cid].extend(batch_rows[cid])
        cases.extend(group)
        print(f'{batch}: {sum(map(len,batch_rows.values()))} timings accepted.',flush=True)
    rows = p.pilot.metric_rows(records,{c['id']:c for c in cases})
    assert len(rows)==len(cases)*len(ids)*2
    p.runner.csv_atomic(folder/'per_seed.csv',rows)
    return rows,cases


def summarize(rows,cases,plan,ids,is_holdout):
    ref = plan['rescreen_controls']['speed']
    scores = p.pilot.metrics(rows,ids)
    assert all(p.pilot.valid(scores[cid]) for cid in plan['rescreen_controls'].values())
    by_map = defaultdict(list)
    for row in rows:
        by_map[row['candidate'],row['map']].append(row)
    assert len(by_map)==len(ids)*len(cases) and all(len(v)==2 for v in by_map.values())
    values = {cid:{key:np.array([np.mean([r[key] for r in by_map[cid,c['id']]]) for c in cases])
                   for key in ('Q','T','H')} for cid in ids if p.pilot.valid(scores[cid])}
    draws = p.base.bootstrap(cases,plan)
    limits = plan['rescreen_gates']
    old_pick = plan['baseline_old_pick']
    candidate_ids = [cid for cid in ids if cid not in plan['rescreen_controls'].values()]
    outcome = {}
    for cid in candidate_ids:
        if cid not in values:
            outcome[cid]={'passed':False,'invalid':True}
            continue
        x,b = values[cid],values[ref]
        time_ratio = p.runner.stats(x['T'],draws,b['T'])
        quality = p.runner.stats(x['Q']-b['Q'],draws)
        distributions={}
        for dist in p.base.DIST:
            ix=np.array([c['dist']==dist for c in cases])
            distributions[dist]={'saving':float(1-x['T'][ix].mean()/b['T'][ix].mean()),
                                 'quality_loss_pp':float((x['Q'][ix]-b['Q'][ix]).mean()),
                                 'hit_loss':float((b['H'][ix]-x['H'][ix]).mean())}
        saving=1-time_ratio['estimate']
        hit_loss=float((b['H']-x['H']).mean())
        guards=quality['estimate']<=limits['quality_loss_pp'] and hit_loss<=limits['hit_loss']
        guards=guards and all(v['quality_loss_pp']<=limits['quality_loss_pp'] and
                              v['saving']>=-limits['max_distribution_slowdown'] for v in distributions.values())
        stable=sum(v['saving']>0 for v in distributions.values())>=limits['min_positive_distributions']
        passed=guards and stable and saving>=limits['saving']
        if is_holdout:
            passed=passed and time_ratio['ci95'][1]<1
        comparison = None
        if is_holdout and old_pick in values:
            comparison = p.runner.stats(x['T'],draws,values[old_pick]['T'])
        outcome[cid]={'saving':saving,'time_ratio':time_ratio,'quality_loss_pp':quality,'hit_loss':hit_loss,
                      'per_distribution':distributions,'guards':guards,'positive_distributions':stable,
                      'time_ratio_vs_old_rank_pick':comparison,'passed':bool(passed)}
    rank=sorted(outcome,key=lambda cid:(-outcome[cid].get('saving',float('-inf')),cid))
    return {'measurements':len(rows),'scores':scores,'results':outcome,'speed_rank':rank,
            'controls':plan['rescreen_controls'],'api_calls':0}


def run(plan):
    p.search.OUT,p.search.PLAN=OUT,PLAN
    p.segmented.POLICY=PLAN
    p.segmented.pinned.set_process_core(p.CORE)
    p.screen.previous.set_highqos()
    engine=p.base.previous.engine
    engine.source=lambda cid:Path(plan['references'][cid])
    solve,aco=p.base.previous.search.old.roco.old.fd.fc.setup()
    p.torch.set_num_threads(plan['torch_threads'])
    models={cid:engine.model(cid) for cid in plan['references']}
    controls=list(plan['rescreen_controls'].values())
    with np.load(DATA,allow_pickle=False) as archive:
        meter=Measurements(archive,plan,solve,aco,models)
        screen=summarize(*evaluate('screen',meter,plan,controls+plan['rescreen_ids']),
                         plan,controls+plan['rescreen_ids'],False)
        p.write(OUT/'screen_summary.json',screen)
        winner=next((cid for cid in screen['speed_rank'] if screen['results'][cid]['passed']),None)
        frozen={'winner':winner,'old_development_rank_pick':plan['baseline_old_pick'],
                'protocol_sha256':p.sha(PLAN),'screen_sha256':p.sha(OUT/'screen_summary.json')}
        lockfile=OUT/'frozen_holdout.json'
        if lockfile.exists():
            assert p.read(lockfile)==frozen
        else:
            p.write(lockfile,frozen)
        confirmation=None
        more_stable=False
        if winner:
            ids=list(dict.fromkeys([*controls,winner,plan['baseline_old_pick']]))
            print('Screen-qualified candidate frozen; opening independent maps.',flush=True)
            confirmation=summarize(*evaluate('holdout',meter,plan,ids),plan,ids,True)
            result=confirmation['results'][winner]
            delta=result['time_ratio_vs_old_rank_pick']
            more_stable=bool(result['passed'] and winner!=plan['baseline_old_pick'] and delta and delta['ci95'][1]<1)
        p.write(OUT/'summary.json',{'screen':screen,'holdout':confirmation,'frozen':frozen,
                                    'improved_selection_supported':more_stable,'api_calls':0})
        p.write(STATE,{'status':'completed','stage':'holdout' if winner else 'screen',
                       'holdout_opened':bool(winner),'improved_selection_supported':more_stable,'api_calls':0})
        print('Zero-API rescreen completed.',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            p.write(STATE,{'status':'running','stage':'preparation','api_calls':0})
            plan=prepare()
            print(f'Frozen zero-API rescreen: {len(plan["rescreen_ids"])} candidates and '
                  f'{len(plan["rescreen_controls"])} controls. Power: {p.segmented.power_status()}',flush=True)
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