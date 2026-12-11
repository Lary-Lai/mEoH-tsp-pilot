"""Evaluate single-move 2-opt on previously recorded B routes, with no solver reruns."""

from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import near_neighbor_two_opt as source


OUT = source.OUT.parent / '20261203_单次2opt收益上限诊断'
CUTOFF = 2.0
ANCHORS = 64
NEIGHBORS = 12
BOOTSTRAP = {'bootstrap_seed': 1846120327, 'bootstrap_draws': 20000}


def legal_pairs(n):
    i, j = np.triu_indices(n, k=2)
    legal = ~((i == 0) & (j == n-1))
    return np.column_stack((i[legal], j[legal]))


def directed_pairs(matrix, route, nearest, count):
    """Try short new links around long tour edges without evaluating 2-opt deltas."""
    n = len(route)
    positions = np.empty(n, dtype=int)
    positions[route] = np.arange(n)
    ends = np.roll(route, -1)
    anchors = np.argsort(-matrix[route, ends], kind='stable')[:ANCHORS]
    chosen = set()
    for rank in range(nearest.shape[1]):
        for i in anchors.tolist():
            first = positions[nearest[route[i], rank]]
            second = (positions[nearest[ends[i], rank]] - 1) % n
            for j in (int(first), int(second)):
                left, right = sorted((i, j))
                if 1 < right - left < n - 1:
                    chosen.add((left, right))
                    if len(chosen) == count:
                        return sorted(chosen)
    raise RuntimeError(f'Directed screening supplied only {len(chosen)} legal pairs')


def none_selected(total, count):
    """Result[k] is the chance a uniform draw contains none of k specified pairs."""
    remaining = np.arange(total, count - 1, -1, dtype=float)
    return np.r_[1., np.cumprod((remaining - count) / remaining), np.zeros(count - 1)]


def random_gain(opportunities, baseline_length, no_hit, target):
    """Exact expectation and target probability after independent uniform draws per route."""
    gains = [np.sort(baseline_length - cost + deltas) for cost, deltas in opportunities]
    values = np.unique(np.concatenate([g[g > 0] for g in gains]))
    survival = np.ones(len(values))
    below_target = 1.
    for g in gains:
        survival *= no_hit[len(g) - np.searchsorted(g, values, side='left')]
        below_target *= no_hit[len(g) - np.searchsorted(g, target, side='left')]
    expectation = np.dot(np.diff(np.r_[0., values]), 1. - survival)
    return float(expectation), float(1. - below_target)


def check_probabilities():
    gains = np.array([0., 0., 1., 2., 3.])
    picks = [max(pair) for pair in combinations(gains, 2)]
    for tours in (1, 2):
        brute = picks if tours == 1 else [max(a, b - 1) for a in picks for b in picks]
        expected, chance = random_gain([(i, gains[gains > 0]) for i in range(tours)],
                                       0., none_selected(len(gains), 2), 2.)
        assert math.isclose(expected, np.mean(brute))
        assert math.isclose(chance, np.mean(np.array(brute) >= 2))


def replay_original(matrix, record, seed, plan):
    """Check that the offline replay reproduces every archived C pair selection."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, plan['repair_seed_suffix']]))
    for saved in record['repairs']:
        route = np.asarray(record['routes'][f"{saved['iteration']}:raw"])
        pairs = source.sample_pairs(len(route), plan['pairs_per_repair'], rng)
        deltas = source.changes(matrix, route, pairs)
        index = int(np.argmin(deltas))
        assert list(pairs[index]) == saved['pair'] and len(pairs) == saved['evaluated']
        assert deltas[index] == saved['predicted_delta']
    return len(record['repairs'])


def evaluate(block, matrix, all_pairs, no_hit, limit_pp, plan):
    names = ('random_replay', 'random_expected', 'directed', 'oracle')
    tag = {key: block['identity'][key] for key in ('map', 'dist', 'seed')}
    b = block['records']['B']
    denominator = block['reference']['baseline']
    target = limit_pp * denominator / 100
    epsilon = plan['accept_epsilon']
    events = [event for event in b['events'] if event['seconds'] <= CUTOFF]
    assert events and events[-1] == b['snapshots']['2s']
    assert all(event['source'] == 'raw' for event in events)
    nearest = np.argsort(np.where(np.eye(len(matrix), dtype=bool), np.inf, matrix),
                         axis=1, kind='stable')[:, :NEIGHBORS]
    records, opportunities = [], []
    rng = np.random.default_rng(np.random.SeedSequence([tag['seed'], plan['repair_seed_suffix']]))
    for event in events:
        route = np.asarray(b['routes'][event['route_key']])
        source.base.audit_route(route, event['objective'], matrix)
        cost = source.closed_length(matrix, route)
        deltas = source.changes(matrix, route, all_pairs)
        valid = -deltas[deltas < -epsilon]
        index = int(np.argmin(deltas))
        oracle = max(0., float(-deltas[index])) if len(valid) else 0.
        if oracle:
            i, j = all_pairs[index]
            repaired = route.copy()
            repaired[i+1:j+1] = route[i+1:j+1][::-1]
            assert abs(cost - source.closed_length(matrix, repaired) - oracle) < 1e-8
        count = plan['pairs_per_repair']
        comparisons = {
            'random_replay': source.sample_pairs(len(route), count, rng),
            'directed': directed_pairs(matrix, route, nearest, count),
        }
        gains = {}
        for name, pairs in comparisons.items():
            assert len(pairs) == len(set(pairs)) == count
            gain = max(0., float(-source.changes(matrix, route, pairs).min()))
            gains[name] = gain if gain > epsilon else 0.
            assert gains[name] <= oracle
        expected, chance = random_gain([(cost, valid)], cost, no_hit, target)
        assert expected <= oracle + 1e-10
        records.append({**tag, 'iteration': event['iteration'], 'seconds': event['seconds'],
                        'snapshot_2s': int(event == events[-1]), 'cost': cost,
                        'improving_pairs': len(valid), 'pairs_meeting_threshold': int(np.sum(valid >= target)),
                        **{f'{name}_pp': value * 100 / denominator for name, value in
                           dict(gains, oracle=oracle, random_expected=expected).items()},
                        'random_probability_meets_threshold': chance})
        opportunities.append((cost, valid))
    last = records[-1]
    expected, chance = random_gain(opportunities, last['cost'], no_hit, target)
    # Ignore hypothetical repair latency here. Keep the best answer among all archived triggers.
    window = {name: max(0., max(row[f'{name}_pp'] + (last['cost']-row['cost'])*100/denominator
                               for row in records)) for name in names if name != 'random_expected'}
    window['random_expected'] = expected * 100 / denominator
    assert all(value <= window['oracle'] + 1e-10 for value in window.values())
    assert window['oracle'] >= last['oracle_pp'] - 1e-10
    return records, {**tag, 'triggers': len(events),
                     **{f'snapshot_{name}_pp': last[f'{name}_pp'] for name in names},
                     'snapshot_random_probability_meets_threshold': last['random_probability_meets_threshold'],
                     'snapshot_improving_pairs': last['improving_pairs'],
                     **{f'window_{name}_pp': window[name] for name in names},
                     'window_random_probability_meets_threshold': chance}


def summarize(rows, maps, draws, limit_pp):
    summary = {}
    for scope in ('snapshot', 'window'):
        table = {}
        for name in ('random_replay', 'random_expected', 'directed', 'oracle',
                     'oracle_minus_random', 'directed_minus_random'):
            def metric(row):
                if name.endswith('_minus_random'):
                    return row[f'{scope}_{name.split("_")[0]}_pp'] - row[f'{scope}_random_expected_pp']
                return row[f'{scope}_{name}_pp']
            values = np.array([metric(row) for row in rows])
            by_map = np.array([np.mean([value for row, value in zip(rows, values) if row['map'] == case['id']])
                               for case in maps])
            ci = np.quantile(by_map[draws].mean(axis=1), [.025, .975])
            table[name] = {'mean_pp': float(values.mean()), 'ci95_pp': ci.tolist(),
                           'median_pp': float(np.median(values))}
            if name in ('random_replay', 'directed', 'oracle'):
                table[name]['blocks_improved'] = int(np.sum(values > 0))
                table[name]['blocks_meeting_threshold'] = int(np.sum(values >= limit_pp))
        table['random_expected']['expected_blocks_meeting_threshold'] = sum(
            row[f'{scope}_random_probability_meets_threshold'] for row in rows)
        summary[scope] = table
    return summary


def main():
    check_probabilities()
    plan = source.read(source.PLAN)
    assert source.sha(source.DATA) == plan['files'][str(source.DATA)]
    assert source.sha(Path(source.__file__)) == plan['files'][str(Path(source.__file__))]
    maps = plan['maps']['development']
    limit_pp = abs(plan['thresholds']['Q'])
    base_dir = source.OUT / 'development'
    inputs = sorted((base_dir / 'raw').glob('*.json'))
    protocol = {'source_protocol_sha256': source.sha(source.PLAN), 'analysis_sha256': source.sha(Path(__file__)),
                'development_blocks': {p.name: source.sha(p) for p in inputs}, 'cutoff': CUTOFF,
                'pairs_budget': plan['pairs_per_repair'], 'anchors': ANCHORS, 'neighbors': NEIGHBORS,
                'threshold_pp': limit_pp, 'api_calls': 0, **BOOTSTRAP}
    path = OUT / 'protocol.json'
    if path.exists():
        assert source.read(path) == protocol, 'Diagnostic inputs differ from the frozen protocol'
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        source.write(path, protocol)
    all_pairs = legal_pairs(400)
    assert len(all_pairs) == 79400 and len(np.unique(all_pairs, axis=0)) == len(all_pairs)
    no_hit = none_selected(len(all_pairs), plan['pairs_per_repair'])
    route_rows, rows = [], []
    checked_triggers = 0
    with np.load(source.DATA, allow_pickle=False) as archive:
        for case in maps:
            points = archive[case['id']]
            assert source.base.fingerprint(points) == case['coordinate_sha256']
            matrix = source.runner.distances(points).astype(np.float32)
            for b in case['blocks']:
                seed = b['seed']
                stem = f"{case['id']}_{seed}.json"
                tag = {'map': case['id'], 'dist': case['dist'], 'seed': seed,
                       'coordinate_sha256': case['coordinate_sha256'],
                       'protocol_sha256': protocol['source_protocol_sha256']}
                reference = base_dir / 'references' / stem
                block = source.checked_pair(source.load_block(base_dir / 'raw' / stem,
                                            {**tag, 'reference_sha256': source.sha(reference)}), b['order'])
                assert block['reference'] == source.load_block(reference, tag)
                checked_triggers += replay_original(matrix, block['records']['C'], seed, plan)
                details, row = evaluate(block, matrix, all_pairs, no_hit, limit_pp, plan)
                route_rows.extend(details)
                rows.append(row)
    assert len(rows) == len(inputs) == 64 and len(maps) == 16
    draws = source.base.bootstrap(maps, BOOTSTRAP)
    by_distribution = {}
    rng = np.random.default_rng(BOOTSTRAP['bootstrap_seed'])
    for dist in source.base.DIST:
        group = [case for case in maps if case['dist'] == dist]
        local_draws = rng.integers(len(group), size=(BOOTSTRAP['bootstrap_draws'], len(group)))
        by_distribution[dist] = summarize([r for r in rows if r['dist'] == dist], group, local_draws, limit_pp)
    result = {'maps': len(maps), 'blocks': len(rows), 'archived_B_routes_at_2s': len(route_rows),
              'archived_C_pair_selections_reproduced': checked_triggers,
              'legal_pairs_per_route': len(all_pairs), 'api_calls': 0,
              'snapshot_mean_improving_pairs': float(np.mean([r['snapshot_improving_pairs'] for r in rows])),
              'snapshot_median_improving_pairs': float(np.median([r['snapshot_improving_pairs'] for r in rows])),
              'summary': summarize(rows, maps, draws, limit_pp), 'by_distribution': by_distribution}
    source.runner.csv_atomic(OUT / 'per_route.csv', route_rows)
    source.runner.csv_atomic(OUT / 'per_seed.csv', rows)
    source.write(OUT / 'summary.json', result)
    for scope, metrics in result['summary'].items():
        print(scope, {name: round(entry['mean_pp'], 6) for name, entry in metrics.items()}, flush=True)
    print(f'{len(route_rows)} B routes, {checked_triggers} original C choices checked; {OUT}', flush=True)


if __name__ == '__main__':
    main()
