"""Retrospective paired validation of TSP candidate selection at three map counts."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HISTORY = HERE / 'runs/objective_comparison_holdout01'
ARCHIVE = HERE.parent / '实验数据存放（标记时间内容）'
CLOCK_RUN = ARCHIVE / '20261202_B前期近邻与第24次切换验证'
OUT = ARCHIVE / '20261202_评分地图规模诊断'
SEED, SPLITS = 2026120204, 5000
SIZES = (4, 8, 12)
PAIRS = ((0, 1), (0, 2), (1, 2))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def load():
    protocol = read(HISTORY / 'protocol.json')
    ids = protocol['ids']
    cases = protocol['instances']
    assert len(ids) == len(set(ids)) == 35 and len(cases) == 24
    level, = protocol['quality_targets']
    values = []
    for case in cases:
        assert len(case['blocks']) == 2 and len({r['seed'] for r in case['blocks']}) == 2
        paired = []
        for block in case['blocks']:
            row = read(HISTORY / 'raw' / (block['id'] + '.json'))
            assert row['valid'] and row['case'] == block and set(row['records']) == set(ids)
            paired.append([[r['gap']['2s'], r['targets'][str(level)]['seconds'],
                            r['gap']['5.09s'], float(r['targets'][str(level)]['hit'])]
                           for cid in ids for r in (row['records'][cid],)])
        values.append(np.mean(paired, axis=0))
    matrix = np.array(values)
    assert np.isfinite(matrix).all() and (matrix[:, :, 1] > 0).all()
    groups = {}
    for i, case in enumerate(cases):
        groups.setdefault(case['dist'], []).append(i)
    assert len(groups) == 4 and all(len(g) == 6 for g in groups.values())
    return ids, [c['id'] for c in cases], list(groups.values()), matrix


def eligible(means, reference, objective):
    q, t, f, h = np.moveaxis(means, -1, 0)
    aq, at, af, ah = np.moveaxis(reference, -1, 0)
    safeguard = t <= 1.10 * at if objective == 0 else q <= aq + .25
    return safeguard & (f <= af + .25) & (h + .05 + 1e-12 >= ah)


def summarize(selected, observation, protection, objective):
    result = {}
    for a, b in PAIRS:
        first, second = observation[:, a, objective], observation[:, b, objective]
        diff = first - second if objective == 0 else 100 * (first / second - 1)
        margin = .25 if objective == 0 else 10.
        avg = float(diff.mean())
        support = float((diff > 1e-10).mean())
        rates = protection[:, [a, b]].mean(axis=0)
        result[f'{SIZES[a]}_vs_{SIZES[b]}'] = {
            'identity_change_rate': float((selected[:, a] != selected[:, b]).mean()),
            'mean_gap_pp_or_time_percent': avg, 'split_quantiles': np.quantile(diff, [.025, .5, .975]).tolist(),
            'larger_sample_better_rate': support, 'larger_sample_better_by_margin_rate': float((diff >= margin).mean()),
            'protection_pass_rates': rates.tolist(),
            'practical_signal': bool(avg >= margin and support >= .60 and rates[1] >= rates[0]),
        }
    return result


def run():
    ids, maps, groups, values = load()
    arrays = np.asarray(groups)
    rng = np.random.default_rng(SEED)
    order = rng.random((SPLITS, 4, 6)).argsort(axis=2)
    partition = np.broadcast_to(arrays, order.shape)
    indices = np.take_along_axis(partition, order, axis=2)
    held = indices[:, :, :3].reshape(SPLITS, 12)
    assert all(not np.intersect1d(row[:, :3], row[:, 3:]).size for row in indices)
    test = values[held].mean(axis=1)
    train = np.stack([values[indices[:, :, 3:3 + n // 4].reshape(SPLITS, n)].mean(axis=1)
                      for n in SIZES], axis=1)
    ref = ids.index('TUNE_4_10')
    rows = [{'split': i, 'held_out_maps': '|'.join(maps[j] for j in held[i]),
             'selection_map_order_by_stratum': '|'.join(maps[j] for j in indices[i, :, 3:].ravel())}
            for i in range(SPLITS)]
    results = {}
    for label, guarded in [('primary', True), ('unconstrained', False)]:
        results[label] = {}
        for objective, name in enumerate(('quality', 'speed')):
            condition = eligible(train, train[:, :, ref:ref + 1, :], objective)
            scores = train[:, :, :, objective]
            selected = (np.where(condition, scores, np.inf) if guarded else scores).argmin(axis=2)
            observation = test[np.arange(SPLITS)[:, None], selected]
            protection = eligible(observation, test[:, ref:ref + 1, :], objective)
            results[label][name] = summarize(selected, observation, protection, objective)
            for i, row in enumerate(rows):
                for j, n in enumerate(SIZES):
                    prefix = f'{label}_{name}_{n}'
                    row[f'{prefix}_id'] = ids[selected[i, j]]
                    for k, metric in enumerate(('Q', 'T', 'F', 'H')):
                        row[f'{prefix}_{metric}'] = observation[i, j, k]
                    row[f'{prefix}_protect'] = bool(protection[i, j])
    temporary = OUT / 'splits.tmp'
    with temporary.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(OUT / 'splits.csv')
    write(OUT / 'summary.json', {'api_calls': 0, 'maps': len(maps), 'candidates': len(ids),
                                'splits': SPLITS, 'seed': SEED, 'results': results})
    print(json.dumps(results['primary'], indent=2), flush=True)


if __name__ == '__main__':
    if read(CLOCK_RUN / 'state.json')['status'] != 'completed':
        raise SystemExit('Timing experiment is not complete.')
    OUT.mkdir(parents=True, exist_ok=True)
    run()
