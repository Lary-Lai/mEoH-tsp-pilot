"""Freeze and dry-run the quality-only versus quality-and-speed comparison."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plain_parameter_search as tuning
from candidate_response import parse_candidate
from final_archive import Evaluation, freeze
import numpy as np

holdout, search, engine = tuning.holdout, tuning.search, tuning.engine
read, write, sha = tuning.read, tuning.write, tuning.sha
OUT = HERE / 'runs/objective_comparison_prep01'
DATA = OUT / 'datasets/cases.npz'
STAGE = OUT / 'design.json'
CALIBRATION_IDS = [tuning.CONTROL, tuning.CHAMPION, 'TUNE_1_11', 'TUNE_3_09', 'TUNE_4_10']
REFERENCES = ['TUNE_4_10', 'TUNE_1_11', 'TUNE_3_09', tuning.CHAMPION]
LEVELS = [12, 24, 40, 60, 80, 120, 160]
SEARCH_SEEDS = [1602611011, 1602611012, 1602611013, 1602611014]


def source(cid):
    if cid == 'TUNE_4_10':
        return HERE / 'runs/plain_parameter_search02_retry/candidates' / f'{cid}.json'
    return tuning.source(cid)


def validate_proposal(content):
    params, removed = parse_candidate(content, engine.normalize)
    if params['style'] != 'adaptive_distance' or params['rank_blend'] != 0 or params['far_floor'] != 0:
        raise ValueError('Only the fixed adaptive_distance family is eligible')
    if any(not low <= params[key] <= high for key, (low, high) in tuning.BOUNDS.items()):
        raise ValueError('Proposal outside the common tuning bounds')
    return params, removed


def parents(arm, history):
    by_id = {row.candidate_id: row for row in history}
    if arm == 'SO':
        return sorted(history, key=lambda row: (row.gap, row.candidate_id))[:2]
    selected = freeze(history, capacity=2)['selected']
    ranked = sorted(history, key=lambda row: (row.seconds, row.gap, row.candidate_id))
    selected.extend(row.candidate_id for row in ranked if row.candidate_id not in selected)
    return [by_id[cid] for cid in selected[:2]]


def dry_run():
    from json import dumps

    params = read(source(tuning.CONTROL))
    assert validate_proposal(dumps({**params, 'type': 'json_object'})) == (params, True)
    for invalid in ({**params, 'style': 'original'}, {**params, 'mix': .9}, {**params, 'extra': 1}):
        try:
            validate_proposal(dumps(invalid))
        except ValueError:
            continue
        raise AssertionError('Out-of-scope proposal accepted')
    rows = [Evaluation('quality', -70.0, 3.0), Evaluation('next_quality', -69.9, 2.8),
            Evaluation('fast', -69.6, 1.2), Evaluation('dominated', -69.0, 4.0)]
    assert [row.candidate_id for row in parents('SO', rows)] == ['quality', 'next_quality']
    assert [row.candidate_id for row in parents('PARETO', rows)] == ['quality', 'fast']
    assert [row.candidate_id for row in parents('PARETO', rows[:2])] == ['quality', 'next_quality']
    return {'clean_and_tagged_config': 'passed', 'bounds_and_structure': 'passed',
            'same_history_different_parent_rule': 'passed'}


def prepare():
    for folder in (OUT / 'raw', DATA.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if STAGE.exists():
        plan = read(STAGE)
        search.old.timing.verify(plan)
        return plan
    for name in ('plain_parameter_search01', 'plain_parameter_search02_retry'):
        parent = HERE / 'runs' / name
        assert read(parent / 'state.json')['status'] == 'completed'
        for cid, digest in read(parent / 'frozen_nominees.json')['sha256'].items():
            if cid in CALIBRATION_IDS:
                assert sha(source(cid)) == digest, cid
    parts = {'cal': 2, **{f'dev{i}': 1 for i in range(1, len(SEARCH_SEEDS) + 1)}, 'test': 6}
    cases = search.old.timing.datasets(DATA, parts, 6026113000)
    with np.load(DATA) as archive:
        fresh = {item.tobytes() for item in archive.values()}
        assert len(fresh) == 48
    for path in HERE.glob('runs/*/datasets/*.npz'):
        if path != DATA:
            with np.load(path) as archive:
                assert not fresh & {item.tobytes() for item in archive.values()}, path
    for i, case in enumerate(cases['cal']):
        case['seed'] = 1602620000 + i
    for i, case in enumerate(cases['test']):
        case['solver_seeds'] = [1602630000 + i * 17 + j for j in range(2)]
    files = [Path(__file__), DATA, HERE / 'candidate_response.py', HERE / 'final_archive.py',
             HERE / 'plain_parameter_search.py', HERE / 'calibrated_holdout.py',
             *(source(cid) for cid in [*CALIBRATION_IDS, 'SO_05', 'B0'])]
    old_plan = read(search.OUT / 'protocol.json')
    files.extend(Path(p) for p in old_plan['files'])
    plan = {
        'cases': cases, 'calibration_candidates': CALIBRATION_IDS, 'target_levels': LEVELS,
        'cap_seconds': search.calibration.CAP, 'references': REFERENCES, 'bounds': tuning.BOUNDS,
        'structure': 'adaptive_distance with rank_blend and far_floor both zero',
        'shared_start': [tuning.CONTROL], 'search_seeds': SEARCH_SEEDS, 'evaluation_checkpoints': [12, 24],
        'evaluation_budget_per_arm_per_seed': 24, 'holdout_first': False,
        'quality': 'Minimize B0@40-normalized gap at 2 seconds. Also record 5.09-second gap as a quality safeguard.',
        'speed': 'Minimize observed time to independently seeded SO_05 quality at the calibrated fixed iteration. Misses charged 5.09s; compare hit rate separately.',
        'calibration_rule': 'Among reference levels with 55%-90% hit rate, median 0.8-4.6 seconds and hits on at least 3 distributions, select closest to 75% hit rate, breaking ties by closeness to median 3 s and then smaller iteration.',
        'arms': {
            'PLAIN': 'Pre-generated bounded stratified parameter samples. No outcome-dependent proposal changes.',
            'SO': 'Common LLM proposal generator. Choose the two lowest 2s-gap parents from full evaluated history.',
            'PARETO': 'Same LLM proposal generator. Choose quality and speed endpoints of the nondominated history; if both coincide, fill from fastest remaining history.',
        },
        'fairness': 'SO and PARETO use identical model, prompt template, schema, starting configurations, cases, scoring routine, proposal slots and retry rules. Both receive parent parameters only, so selection is the only intended difference. Initial two parent slots use the shared start while fewer than two parents exist. Invalid or duplicate proposals are logged and do not count as effective evaluations; cap at 36 attempts per arm/seed and flag incomplete pairs separately. PLAIN shares the bounds and valid evaluation quota, and uses zero API.',
        'nomination': 'At each checkpoint nominate up to three nondominated non-start proposals by shared endpoint-preserving rule. Freeze hashes for all nominees and controls before opening holdout.',
        'primary': 'At checkpoint 24, paired MEoH-free comparison of Pareto minus SO gains over references in 2s gap/time hypervolume. Freeze normalization from dev before holdout, require positive point difference in >=3/4 search pairs and lower paired 95% CI >0. Report Pareto vs PLAIN and 12-to-24 changes separately.',
        'practical': 'At equal time: >=0.25 pp 2s gap improvement. At equal target: >=10% faster by point estimate, no more than 0.25 pp 5.09s gap loss, and no fewer observed hits. Paired uncertainty from stratified bootstrap over holdout instances after averaging two seeds. Keep search-repetition counts separate from test-instance uncertainty.',
        'files': {str(p): sha(p) for p in files},
    }
    write(STAGE, plan)
    return plan


def calibrate(plan):
    holdout.OUT = OUT
    engine.source = source
    solve, aco = search.old.roco.old.fd.fc.setup()
    models = {cid: engine.model(cid) for cid in [*CALIBRATION_IDS, 'SO_05', 'B0']}
    solve(np.random.default_rng(83).random((40, 2)), 83, models['B0'], aco, max_iterations=2)
    results = []
    with np.load(DATA) as arrays:
        for j, case in enumerate(plan['cases']['cal'], 1):
            name = case['id']
            points = arrays[name]
            ref_path = OUT / 'raw' / f'{name}_reference.json'
            if not ref_path.exists():
                seed = case['seed']
                base = solve(points, seed, models['B0'], aco, max_iterations=40)['fixed']['40']['objective']
                trace = solve(points, seed + 91373, models['SO_05'], aco, max_iterations=max(LEVELS))['trace']
                targets = {str(level): trace[level - 1]['objective'] for level in LEVELS}
                write(ref_path, {'baseline': base, 'targets': targets})
            results.append(holdout.measure(case, points, models, {**plan, 'ids': CALIBRATION_IDS}, solve, aco))
            print(f'Calibrated {j}/8 cases', flush=True)
    return results


def summarize(plan, rows, checks):
    stats = {}
    for level in LEVELS:
        records = [(row['case']['dist'], p['targets'][str(level)]) for row in rows for p in row['records'].values()]
        by_dist = {dist: float(np.mean([p['hit'] for d, p in records if d == dist]))
                   for dist in search.old.roco.old.DISTS}
        stats[level] = {
            'hit_rate': float(np.mean([p['hit'] for _, p in records])),
            'median_seconds': float(np.median([p['seconds'] for _, p in records])),
            'hits_by_distribution': by_dist,
        }
    acceptable = [level for level, r in stats.items() if .55 <= r['hit_rate'] <= .90
                  and .8 <= r['median_seconds'] <= 4.6
                  and sum(rate > 0 for rate in r['hits_by_distribution'].values()) >= 3]
    selected = min(acceptable, key=lambda level: (abs(stats[level]['hit_rate'] - .75),
                                                  abs(stats[level]['median_seconds'] - 3), level), default=None)
    result = {'api_calls': 0, 'cases': len(rows), 'profiles_per_case': len(CALIBRATION_IDS),
              'checks': checks, 'levels': stats, 'selected_reference_iteration': selected}
    write(OUT / 'calibration.json', result)
    final = {**plan, 'selected_reference_iteration': selected,
             'calibration_sha256': sha(OUT / 'calibration.json'), 'status': 'ready' if selected else 'needs_calibration'}
    write(OUT / 'protocol.json', final)
    print(f'Preparation complete: selected iteration {selected}', flush=True)


if __name__ == '__main__':
    checks = dry_run()
    design = prepare()
    summarize(design, calibrate(design), checks)
