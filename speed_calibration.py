"""Calibrate time to solve against two precomputed per-instance quality levels."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recovery_evaluation as recovered
import numpy as np

online, pilot, engine = recovered.online, recovered.pilot, recovered.engine
read, write, sha = recovered.read, recovered.write, recovered.sha
OUT = HERE / 'runs' / 'speed_calibration01'
DATA = HERE / 'runs' / 'pilot01' / 'datasets' / 'cases.npz'
BASE_PLAN = DATA.parent.parent / 'protocol.json'
LEVELS = (8, 12, 16, 24, 32, 40)
IDS = [*online.STRONG, 'O2_PARETO_05']
CAP = online.CUTOFF


def quality_targets(points, seed, solve, aco, levels):
    trace = solve(points, seed + 91373, engine.model('SO_05'), aco, max_iterations=40)['trace']
    return {str(n): trace[n - 1]['objective'] for n in levels}


def timed(points, seed, fn, solve, aco):
    return solve(points, seed, fn, aco, deadlines=pilot.CAPS, max_iterations=12)


def attainment(run, targets):
    trace = run['trace']
    result = {}
    for level, target in targets.items():
        first = next((r['seconds'] for r in trace if r['seconds'] <= CAP and r['objective'] <= target), None)
        result[level] = {'seconds': first if first is not None else CAP, 'hit': first is not None}
    return result


def monitored_run(points, seed, model, solve, aco):
    monitor = online.roco.old.fd.monitor
    for _ in range(20):
        if monitor.dd2_running() or (OUT / 'STOP').exists():
            raise SystemExit(2)
        a = monitor.ticks()
        result = timed(points, seed, model, solve, aco)
        b = monitor.ticks()
        busy = 1 - (b[0] - a[0]) / max(1, b[1] - a[1])
        if busy <= .25 and not monitor.dd2_running():
            return result, busy
    raise RuntimeError('Could not measure under stable CPU load')


def calibrate():
    OUT.mkdir(parents=True, exist_ok=True)
    engine.source = recovered.source
    plan_path = OUT / 'protocol.json'
    if plan_path.exists():
        plan = read(plan_path)
        online.timing.verify(plan)
    else:
        base = read(BASE_PLAN)
        assert sha(DATA) == base['files'][str(DATA)]
        inputs = [Path(__file__), BASE_PLAN, DATA, *(recovered.source(cid) for cid in IDS)]
        plan = {'api_calls': 0, 'cases': base['instances']['development'], 'candidates': IDS,
                'levels': list(LEVELS), 'cap': CAP,
                'method': 'Targets are SO_05 fixed-iteration results with a separate solver seed. Choose two levels closest to desired median times 1.5 and 3.2 s; admissible if >=60% hit, median >=0.4 s, and time standard deviation >=0.15 s. Favor distinct levels with >=0.35 s median separation.',
                'files': {str(path): sha(path) for path in inputs}}
        write(plan_path, plan)
    solve, aco = online.roco.old.fd.fc.setup()
    models = {cid: engine.model(cid) for cid in IDS}
    solve(np.random.default_rng(71).random((40, 2)), 71, models[IDS[0]], aco, max_iterations=2)
    records = []
    with np.load(DATA) as points:
        for case in plan['cases']:
            name, seed = case['id'], case['seed']
            path = OUT / f'{name}.json'
            if not path.exists():
                targets = quality_targets(points[name], seed, solve, aco, LEVELS)
                profiles = {}
                for cid in IDS:
                    run, busy = monitored_run(points[name], seed, models[cid], solve, aco)
                    profiles[cid] = {'targets': attainment(run, targets), 'busy': busy}
                write(path, {'case': case, 'targets': targets, 'profiles': profiles})
            records.append(read(path))
            print(f'Calibration {len(records)}/{len(plan["cases"])} saved', flush=True)

    stats = {}
    for n in LEVELS:
        samples = [row['targets'][str(n)] for r in records for row in r['profiles'].values()]
        seconds = [row['seconds'] for row in samples]
        stats[n] = {'hit_rate': float(np.mean([row['hit'] for row in samples])),
                    'median_seconds': float(np.median(seconds)), 'sd_seconds': float(np.std(seconds))}
    pairs = [(a, b) for a in LEVELS for b in LEVELS if a < b
             and all(stats[k]['hit_rate'] >= .6 and stats[k]['median_seconds'] >= .4
                     and stats[k]['sd_seconds'] >= .15 for k in (a, b))
             and stats[b]['median_seconds'] - stats[a]['median_seconds'] >= .35]
    selected = min(pairs, key=lambda p: abs(stats[p[0]]['median_seconds'] - 1.5)
                   + abs(stats[p[1]]['median_seconds'] - 3.2), default=None)
    report = {'cases': len(records), 'profiles': len(IDS), 'api_calls': 0, 'levels': stats,
              'selected_iterations': list(selected) if selected else None}
    write(OUT / 'summary.json', report)
    print(report, flush=True)
    return report


if __name__ == '__main__':
    calibrate()
