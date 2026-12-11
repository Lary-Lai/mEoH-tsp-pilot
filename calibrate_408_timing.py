"""Short archive-matched recheck of timing, iteration throughput, and target hits."""

import argparse
from collections import Counter
import math
import msvcrt
from pathlib import Path
import random
from statistics import mean, median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_408_independent_confirmation as previous
import numpy as np
import torch

pilot, base, runner = previous.pilot, previous.base, previous.runner
read, write, sha = previous.read, previous.write, previous.sha
save_block, load_block = previous.save_block, previous.load_block
ARMS = previous.ARMS
OUT = previous.OUT.parent / '20261204_408与两次换边短时计时校准'
PLAN = OUT / 'protocol.json'
ARCHIVES = {'pilot': pilot.OUT, 'confirmation': previous.OUT}
CAP = pilot.frozen.frozen.CAP


def credits(data):
    return {'iterations_2s': data['iterations_at']['2s'], 'iterations_cap': data['iterations_at']['5.09s'],
            'hit': data['hit'], 'T': data['hit_seconds'], 'Q': data['gap']['2s']}


def prepare():
    if PLAN.exists():
        plan = read(PLAN)
        base.timing.verify(plan)
        return plan
    old, recent = read(pilot.PLAN), read(previous.PLAN)
    for plan,path in ((old,pilot.OUT),(recent,previous.OUT)):
        base.timing.verify(plan)
        assert read(path/'state.json')['status'] == 'completed'
    refs = recent['config_ids']
    specs = recent['specs']
    assert pilot.identifier(specs[previous.REF]) == refs[previous.REF] == old['controls'][pilot.START]
    assert pilot.identifier(specs[previous.NEW]) == refs[previous.NEW] == previous.FROZEN_ID
    assert recent['deadlines'] == old['deadlines']
    locked = [Path(__file__), pilot.PLAN, previous.PLAN, pilot.DATA, previous.DATA]
    examples = []
    selected = {'pilot': old['maps']['holdout'], 'confirmation': recent['cases']}
    for label, subset in selected.items():
        for index, dist in enumerate(base.DIST):
            case = min((c for c in subset if c['dist'] == dist), key=lambda c: c['id'])
            seed = min(case['solver_seeds']) if label == 'pilot' else min(b['seed'] for b in case['blocks'])
            name = pilot.frozen.frozen.block_path(case, seed)
            if label == 'pilot':
                path = pilot.OUT/'holdout'
                records = {}
                refpath = path/'references'/name
                expected_id = pilot.frozen.frozen.identity(case, seed, sha(pilot.PLAN))
                for arm in ARMS:
                    raw = path/'raw'/f'{Path(name).stem}_{refs[arm]}.json'
                    tag = {**expected_id, 'reference_sha256': sha(refpath), 'candidate': refs[arm]}
                    data = load_block(raw, tag)
                    records[arm] = data['result']
                    assert load_block(refpath, expected_id) == data['reference']
                    locked.append(raw)
            else:
                path = previous.OUT/'confirmation'
                refpath = path/'references'/name
                expected_id = pilot.frozen.frozen.identity(case, seed, sha(previous.PLAN))
                raw = path/'raw'/name
                tag = {**expected_id, 'reference_sha256': sha(refpath)}
                data = load_block(raw, tag)
                assert load_block(refpath, expected_id) == data['reference']
                records = data['records']
                locked.append(raw)
            reference = load_block(refpath, expected_id)
            locked.append(refpath)
            first = list(ARMS if index%2 == 0 else ARMS[::-1])
            examples.append({'archive': label, 'case': case['id'], 'dist': dist, 'seed': seed,
                             'fingerprint': case['coordinate_sha256'],
                             'reference': {k: reference[k] for k in ('baseline', 'target')},
                             'archived': {arm: credits(r) for arm,r in records.items()},
                             'timed_orders': [first, list(reversed(first))], 'fixed_order': list(reversed(first))})
    rng = random.Random(1946120401)
    rng.shuffle(examples)
    carry = ('ants','directed_neighbors','accept_epsilon','deadlines','cpu_limit','attempt_limit','torch_threads')
    plan = {k: recent[k] for k in carry}
    plan.update(files={**recent['files'], **{str(p):sha(p) for p in locked}}, examples=examples, specs=specs,
                ids=refs, fixed_iterations=40, throughput_fraction=.8, hit_minimum=.75,
                repeat_tolerance=.15, date='2026-12-04', api_calls=0,
                python=sys.version, torch=str(torch.__version__), numpy=np.__version__)
    write(PLAN,plan)
    return plan


def stop_reason():
    if (OUT/'STOP').exists():
        return 'stop_requested'
    if base.monitor.dd2_running():
        return 'DD2'
    return None


def measure(example, points, aco, plan):
    case, seed = example['case'], example['seed']
    assert base.fingerprint(points) == example['fingerprint']
    tag = {'protocol_sha256': sha(PLAN), 'case': case, 'seed': seed, 'archive': example['archive']}
    final = OUT/'raw'/f'{case}_{seed}.json'
    if final.exists():
        return load_block(final, tag)
    work = [('timed', repeat+1, arm) for repeat, order in enumerate(example['timed_orders']) for arm in order]
    work += [('fixed', 1, arm) for arm in example['fixed_order']]
    for i in range(plan['attempt_limit']):
        if reason := stop_reason():
            raise InterruptedError(reason)
        attempt = OUT/'attempts'/f'{case}_{seed}_{i:02}.json'
        if attempt.exists():
            row = load_block(attempt,tag)
            if row['reason'] is None:
                break
            continue
        row = {'identity': tag, 'attempt':i, 'reason':'incomplete','runs':[]}
        save_block(attempt,row)
        for mode,repeat,arm in work:
            if reason := stop_reason():
                row['reason'] = reason
                break
            before = base.monitor.ticks()
            cpu0,wall0 = time.process_time(),time.perf_counter()
            fixed = plan['fixed_iterations'] if mode == 'fixed' else None
            rec = pilot.trajectory(points,seed,plan['specs'][arm],aco,example['reference'],plan,fixed=fixed)
            cpu_sec, wall_sec = time.process_time()-cpu0,time.perf_counter()-wall0
            after = base.monitor.ticks()
            busy = 1-(after[0]-before[0])/max(1,after[1]-before[1])
            row['runs'].append({'arm':arm,'mode':mode,'repeat':repeat,'cpu_busy':busy,
                                'process_cpu_seconds':cpu_sec,'wall_with_audit_seconds':wall_sec,'data':rec})
            reason = stop_reason()
            if reason or busy>plan['cpu_limit']:
                row['reason'] = reason or 'system_cpu'
                break
            save_block(attempt,row)
        if row['reason']=='incomplete':
            row['reason'] = None
        save_block(attempt,row)
        if row['reason'] is None:
            break
        if row['reason'] != 'system_cpu':
            raise InterruptedError(row['reason'])
        print(f'CPU retry {case} attempt {i+1}',flush=True)
        time.sleep(2)
    else:
        raise RuntimeError(f'Retry budget exhausted for {case}')
    assert [(r['mode'],r['repeat'],r['arm']) for r in row['runs']] == work
    save_block(final,row)
    return row


def summary(blocks, plan):
    rows = []
    repeats = []
    for block,example in zip(blocks,plan['examples'],strict=True):
        for trial in block['runs']:
            arm, mode, r = trial['arm'], trial['mode'], trial['data']
            observed = pilot.frozen.prior.score_events(r['events'],r['trace'],example['reference'])
            assert all(r[k]==v for k,v in observed.items())
            if r['algorithm_error'] is None:
                pilot.frozen.verify_repairs(r,2,{**plan,'pairs_per_repair':256},timed=mode=='timed')
            rows.append({'archive':example['archive'],'map':example['case'],'dist':example['dist'],'arm':arm,'mode':mode,
                         'repeat':trial['repeat'],**credits(r),'finished_iterations':len(r['trace']),
                         'event_wall_seconds':r['seconds'],'process_cpu_seconds':trial['process_cpu_seconds'],
                         'wall_with_audit_seconds':trial['wall_with_audit_seconds'],'cpu_busy':trial['cpu_busy'],
                         'algorithm_failure':bool(r['algorithm_error'])})
        for arm in ARMS:
            runs = [x['data'] for x in block['runs'] if x['arm']==arm and x['mode']=='timed']
            fixed = next(x['data'] for x in block['runs'] if x['arm']==arm and x['mode']=='fixed')
            def raw(r):
                return [(s['objective'],r['routes'][s['route_key']]) for s in r['trace']]
            for run in runs:
                a,b = raw(run),raw(fixed)
                n=min(len(a),len(b))
                assert a[:n]==b[:n]
            n1,n2=(r['iterations_at']['5.09s'] for r in runs)
            repeats.append(abs(n1-n2)/max(1,(n1+n2)/2))
    assert len(rows)==48
    runner.csv_atomic(OUT/'per_run.csv',rows)
    result={}
    for label in ARCHIVES:
        result[label]={}
        for arm in ARMS:
            timed=[r for r in rows if r['archive']==label and r['arm']==arm and r['mode']=='timed']
            fixed=[r for r in rows if r['archive']==label and r['arm']==arm and r['mode']=='fixed']
            archived=[e['archived'][arm] for e in plan['examples'] if e['archive']==label]
            result[label][arm]={
                'archived_iterations_2s':mean(r['iterations_2s'] for r in archived),
                'archived_iterations_cap':mean(r['iterations_cap'] for r in archived),
                'archived_hits':sum(r['hit'] for r in archived),
                'new_iterations_2s':mean(r['iterations_2s'] for r in timed),
                'new_iterations_cap':mean(r['iterations_cap'] for r in timed),
                'new_hits':sum(r['hit'] for r in timed),
                'new_mean_T':mean(r['T'] for r in timed),
                'fixed_median_wall':median(r['event_wall_seconds'] for r in fixed),
                'fixed_median_process_cpu':median(r['process_cpu_seconds'] for r in fixed)}
    ref_ok={}
    for arm in ARMS:
        fast=result['pilot'][arm]
        run=[r for r in rows if r['arm']==arm and r['mode']=='timed']
        ref_ok[arm]={
            'overall_iterations_2s':mean(r['iterations_2s'] for r in run),
            'overall_iterations_cap':mean(r['iterations_cap'] for r in run),
            'overall_hits':sum(r['hit'] for r in run),
            'threshold_2s':fast['archived_iterations_2s']*plan['throughput_fraction'],
            'threshold_cap':fast['archived_iterations_cap']*plan['throughput_fraction'],
            'threshold_hits':len(run)*plan['hit_minimum']}
    repeat_delta=median(repeats)
    passed=all(r['overall_iterations_2s']>=r['threshold_2s'] and r['overall_iterations_cap']>=r['threshold_cap']
               and r['overall_hits']>=r['threshold_hits'] for r in ref_ok.values())
    rejected=Counter(why for p in (OUT/'attempts').glob('*.json') if (why:=read(p)['row']['reason']) is not None)
    return {'by_archive':result,'throughput_checks':ref_ok, 'repeat_median_relative_iteration_difference':repeat_delta,
            'recovery_gate_passed':passed and repeat_delta<=plan['repeat_tolerance'],
            'raw_prefix_consistent':True,'algorithm_failures':sum(r['algorithm_failure'] for r in rows),
            'rejected_attempts':dict(rejected),'timed_runs':32,'fixed_runs':16,'api_calls':0}


def run(resume):
    if resume and not PLAN.exists():
        raise RuntimeError('No frozen protocol to resume')
    plan=prepare()
    status=OUT/'state.json'
    if status.exists() and read(status)['status']=='completed':
        print('Timing calibration already completed.',flush=True)
        return 0
    _,aco=base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    before=time.perf_counter()
    try:
        blocks=[]
        with np.load(pilot.DATA,allow_pickle=False) as old, np.load(previous.DATA,allow_pickle=False) as current:
            opened={'pilot':old,'confirmation':current}
            for ex in plan['examples']:
                blocks.append(measure(ex,opened[ex['archive']][ex['case']],aco,plan))
                write(status,{'status':'running','blocks':len(blocks),'total':len(plan['examples']),'api_calls':0})
                print(f'Calibration: {len(blocks)}/{len(plan["examples"])} case blocks',flush=True)
        result=summary(blocks,plan)
        write(OUT/'summary.json',{**result,'protocol_sha256':sha(PLAN),'session_seconds':time.perf_counter()-before})
        write(status,{'status':'completed','blocks':len(blocks),'total':8,'api_calls':0})
        print(f'Calibration complete. Recovery gate: {result["recovery_gate_passed"]}',flush=True)
        return 0
    except InterruptedError as exc:
        progress=read(status) if status.exists() else {}
        write(status,{**progress,'status':'paused','reason':str(exc),'api_calls':0})
        print(f'Paused: {exc}',flush=True)
        return 0


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    for child in ('raw','attempts'):
        (OUT/child).mkdir(exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            sys.exit(run(args.resume))
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
