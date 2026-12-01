"""Evaluate recovered proposals against remeasured controls on the original search cases."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import online_search as online
from final_archive import Evaluation, freeze
from recover_online_candidates import RECOVERY
import numpy as np

pilot, engine = online.pilot, online.engine
read, write, sha = online.read, online.write, online.sha
OUT = HERE / 'runs' / 'online01_recovery_evaluation'
DATA = online.OUT / 'datasets/search.npz'
PLAN = OUT / 'protocol.json'


def source(cid):
    recovered = RECOVERY / 'candidates' / f'{cid}.json'
    return recovered if recovered.is_file() else online.source(cid)


def prepare():
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        plan = read(PLAN)
        online.timing.verify(plan)
        return plan
    original_path = online.OUT / 'protocol.json'
    original = read(original_path)
    online.timing.verify(original)
    recovery_path = RECOVERY / 'manifest.json'
    manifest = read(recovery_path)
    assert manifest['recovered'] == 51 and manifest['original_protocol_sha256'] == sha(original_path)
    original_nominees = online.OUT / 'frozen_nominees.json'
    frozen = read(original_nominees)
    for cid, digest in frozen['candidate_sha256'].items():
        assert sha(online.source(cid)) == digest, cid
        assert source(cid) == online.source(cid), cid
    for cid, row in manifest['candidates'].items():
        assert sha(source(cid)) == row['candidate_sha256'], cid
        assert sha(online.OUT / 'responses' / f'{cid}.json') == row['response_sha256'], cid
    paths = [Path(__file__), recovery_path, original_path, original_nominees, DATA,
             *(Path(path) for path in original['files']),
             *(source(cid) for cid in frozen['candidate_sha256']),
             *(source(cid) for cid in manifest['candidates'])]
    batches = {}
    for i, (batch, cases) in enumerate(original['cases'].items(), 1):
        groups = {}
        for arm in online.ARMS:
            groups[arm] = {
                'previous': frozen['batches'][batch][arm],
                'recovered': [cid for cid, row in manifest['candidates'].items()
                              if row['batch'] == f'O{i}' and row['arm'] == arm],
            }
        batches[batch] = {'cases': cases, 'arms': groups}
    plan = {
        'api_calls': 0, 'screening_only': True, 'batches': batches,
        'reference_ids': frozen['references'], 'budgets': pilot.CAPS,
        'timing': 'Use the same instance and seed as the original search. All recovered candidates and controls rerun in randomized order in a shared block. Retain any noisy attempt and rerun the case.',
        'quality_screen': 'At each budget compare to strongest of the three references by mean gap in that batch. A candidate is promising if mean improvement is at least 0.25 pp and it wins at least 3 of 4 paired cases.',
        'front': 'Within each arm compare frozen previous nominees plus three references versus the same set plus recovered candidates. Fixed-iteration time and 5.09-second gap are exploratory.',
        'files': {str(path): sha(path) for path in paths},
    }
    write(PLAN, plan)
    return plan


def analyze(batch, rows, groups, refs):
    ids = list(rows[0]['records'])
    budget_gaps = {cid: {budget: np.array([r['records'][cid]['gap'][budget] for r in rows])
                         for budget in pilot.CAPS} for cid in ids}
    metrics = {cid: {'gap': {budget: float(values.mean()) for budget, values in budget_gaps[cid].items()},
                     'seconds12': float(np.mean([r['records'][cid]['seconds12'] for r in rows]))} for cid in ids}
    strongest = {budget: min(refs, key=lambda cid: (metrics[cid]['gap'][budget], cid)) for budget in pilot.CAPS}

    def archive(candidates):
        rows = [Evaluation(cid, metrics[cid]['gap']['5.09s'], metrics[cid]['seconds12'])
                for cid in candidates]
        return freeze(rows)

    result = {}
    for arm, candidates in groups.items():
        recovered = candidates['recovered']
        comparison = list(dict.fromkeys(refs + candidates['previous']))
        before = archive(comparison)
        after = archive(comparison + recovered)
        budgets = {}
        for budget, ref in strongest.items():
            def score(cid):
                return metrics[cid]['gap'][budget], cid

            def compare(cid):
                diff = budget_gaps[cid][budget] - budget_gaps[ref][budget]
                return {'id': cid, 'gap_difference_pp': float(diff.mean()), 'wins': int(np.sum(diff < 0))}

            best = min(recovered, key=score)
            detail = [compare(cid) for cid in sorted(recovered, key=score)]
            budgets[budget] = {'best_recovered': compare(best),
                               'best_previous_or_control': compare(min(comparison, key=score)),
                               'qualified': [x for x in detail if x['gap_difference_pp'] <= -.25 and x['wins'] >= 3]}
        result[arm] = {'recovered_count': len(recovered), 'previous_nominees': candidates['previous'],
                       'before': before, 'after': after,
                       'recovered_on_front': [cid for cid in after['front'] if cid in recovered],
                       'budgets': budgets}
    write(OUT / f'{batch}.json', {'strongest_references': strongest, 'metrics': metrics, 'arms': result})
    return {'strongest_references': strongest, 'arms': result}


def run():
    plan = prepare()
    engine.source = source
    pilot.OUT = OUT
    solve, aco = online.roco.old.fd.fc.setup()
    warm = np.random.default_rng(68).random((40, 2))
    solve(warm, 68, engine.model('B0'), aco, max_iterations=2)
    results, trajectories = {}, 0
    with np.load(DATA) as arrays:
        for batch, config in plan['batches'].items():
            ids = sorted(set(plan['reference_ids']) | {cid for arm in config['arms'].values()
                                                       for values in arm.values() for cid in values})
            cases = config['cases']
            rows = pilot.evaluate(cases, ids, arrays, solve, aco)
            trajectories += len(rows) * len(ids)
            results[batch] = analyze(batch, rows, config['arms'], plan['reference_ids'])
            print(f'{batch} complete', flush=True)
    write(OUT / 'summary.json', {'api_calls': 0, 'trajectories': trajectories, 'recovered_candidates': 51,
                                 'screening_only': True, 'batches': results})
    print('Recovered candidates evaluated', flush=True)


if __name__ == '__main__':
    run()
