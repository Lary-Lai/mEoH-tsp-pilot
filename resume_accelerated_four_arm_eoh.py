"""Resume the frozen experiment after verifying the candidate identity repair."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_accelerated_four_arm_eoh as experiment

p = experiment.p
OUTPUT = experiment.ROOT / 'online'
PROTOCOL = OUTPUT / 'protocol.json'
REPAIR = OUTPUT / 'candidate_identity_repair.json'
original_menu = experiment.menu_for


def repaired_menu(parent_ids, configs, seen, seed, step, plan):
    # Frozen parents are stored under readable aliases. Their configuration
    # digests must also be excluded, just as generated parent digests already are.
    known = {p.pilot.identifier(configs[cid]) for cid in set(parent_ids) | set(plan['seed_ids'])}
    return original_menu(parent_ids, configs, seen | known, seed, step, plan)


def verify_repair():
    plan = p.read(PROTOCOL)
    p.base.timing.verify(plan)
    checkpoint = p.read(OUTPUT / 'state.json')
    assert checkpoint['rep'] == 'pair1' and checkpoint['round'] == 2
    assert checkpoint['status'] == 'error' and not checkpoint['unresolved_submissions']
    folder = OUTPUT / 'pair1'
    cases = {case['id']: case for case in plan['maps']['pair1']}
    measured = {}
    for path in (folder/'segments').glob('*/accepted.json'):
        identity = p.read(path)['row']['identity']
        block = p.pilot.load_block(path, identity)
        pos = block['attempt']
        attempt = path.parent / f'attempt_{pos:02}'
        for label in ('before', 'after'):
            sentinel = attempt / label / 'result.json'
            assert p.sha(sentinel) == block[f'{label}_sha256'] and p.read(sentinel)['passed']
        offset = identity['offset']
        assert offset not in measured
        measured[offset] = p.pilot.metric_rows(block['records'], cases)
    assert set(measured) == {0, 1, 2}
    configs = plan['configs'].copy()
    starts = plan['seed_ids']
    seed = plan['search_seeds']['pair1']
    histories = {arm: [] for arm in experiment.ARMS}
    scores = p.pilot.metrics(measured[0], starts)
    preserved_replies = {}
    for step in (1, 2):
        for arm in experiment.ARMS:
            pool = experiment.parents(arm, histories[arm], scores, plan)
            menu = repaired_menu(pool, configs, set(starts + histories[arm]), seed, step, plan)
            name = f'{step:02}_{arm}.json'
            assert p.read(folder/'proposals'/name) == {'parents': pool, 'menu': menu}
            reply = folder/'responses'/name
            saved = p.read(reply)
            assert saved['status'] == 200
            assert saved['identity'] == {'parents': pool, 'menu': [x['id'] for x in menu], 'model': plan['model']}
            item = menu[saved['selected']]
            histories[arm].append(item['id'])
            assert configs.setdefault(item['id'], item['spec']) == item['spec']
            preserved_replies[name] = p.sha(reply)
        rows = measured[step]
        scores.update(p.pilot.metrics(rows, {row['candidate'] for row in rows}))
    assert len(list((folder/'responses').glob('*.json'))) == len(preserved_replies) == 8
    failure_arm = experiment.ARMS[(3 + 1) % len(experiment.ARMS)]
    pool = experiment.parents(failure_arm, histories[failure_arm], scores, plan)
    seen = set(starts + histories[failure_arm])
    try:
        original_menu(pool, configs, seen, seed, 3, plan)
    except AssertionError:
        pass
    else:
        raise RuntimeError('Recorded proposal failure was not reproduced')
    for arm in experiment.ARMS:
        pool = experiment.parents(arm, histories[arm], scores, plan)
        seen = set(starts + histories[arm])
        fixed = repaired_menu(pool, configs, seen, seed, 3, plan)
        assert len({item['id'] for item in fixed}) == 6
        assert all(item['spec'] != configs[item['parent']] for item in fixed)
    p.write(REPAIR, {'protocol_sha256': p.sha(PROTOCOL), 'repair_sha256': p.sha(Path(__file__)),
                     'previous_state': checkpoint, 'verified_responses': preserved_replies,
                     'failure_arm': failure_arm, 'failure_round': 3,
                     'fix': 'Deduplicate frozen parents using both their aliases and configuration digests.',
                     'accepted_search_measurements': sum(map(len, measured.values())),
                     'prior_development_scores': scores, 'prior_candidates_by_arm': histories})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--key-stdin', action='store_true')
    args = parser.parse_args()
    if not REPAIR.exists():
        verify_repair()
    checked = p.read(REPAIR)
    assert checked['protocol_sha256'] == p.sha(PROTOCOL) and checked['repair_sha256'] == p.sha(Path(__file__))
    for name, digest in checked['verified_responses'].items():
        assert p.sha(OUTPUT/'pair1'/'responses'/name) == digest
    print(f'Candidate identity repair verified against {len(checked["verified_responses"])} saved API receipts.',
          flush=True)
    if not args.verify_only:
        experiment.menu_for = repaired_menu
        sys.argv = [sys.argv[0], '--key-stdin'] if args.key_stdin else [sys.argv[0]]
        experiment.main()


if __name__ == '__main__':
    main()
