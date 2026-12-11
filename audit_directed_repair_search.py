"""Zero-API validation and replay of parent selection on the frozen reference panel."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_archive import Evaluation, freeze
import directed_two_opt_reference_panel as panel
import prepare_objective_comparison as search


def design(candidate, frozen_models):
    """Normalize one shared candidate representation before scoring or deduplication."""
    if set(candidate) != {'construction', 'near', 'repair'}:
        raise ValueError('Expected construction, near, and repair fields')
    if any(type(candidate[key]) is not bool for key in ('near', 'repair')):
        raise ValueError('Component switches must be Boolean')
    construction = candidate['construction']
    if isinstance(construction, str) and construction in frozen_models:
        model = construction
    elif isinstance(construction, dict):
        model, _ = search.validate_proposal(json.dumps(construction))
    else:
        raise ValueError('Unknown frozen construction or unsupported parameters')
    return {**candidate, 'construction': model}


def audit():
    protocol = panel.read(panel.PLAN)
    panel.base.timing.verify(protocol)
    assert panel.read(panel.OUT / 'state.json')['status'] == 'completed'
    summary_path = panel.OUT / 'summary.json'
    summary = panel.read(summary_path)
    assert summary['protocol_sha256'] == panel.sha(panel.PLAN)
    frozen_models = {arm['model'] for arm in protocol['arms'].values()}
    equivalent_parameters = {}
    for model in frozen_models:
        path = Path(protocol['references'][model])
        if path.suffix.lower() == '.json':
            try:
                equivalent_parameters[model], _ = search.validate_proposal(path.read_text(encoding='utf-8'))
            except ValueError:
                # Frozen candidates can belong to a different family than proposed parameters.
                pass
    def key(value):
        canonical = design(value, frozen_models)
        model = canonical['construction']
        if isinstance(model, str) and model in equivalent_parameters:
            canonical['construction'] = equivalent_parameters[model]
        return json.dumps(canonical, sort_keys=True, allow_nan=False)
    configurations = {name: {'construction': config['model'], 'near': config['near'], 'repair': config['repair']}
                      for name, config in protocol['arms'].items()}
    signatures = {key(row) for row in configurations.values()}
    assert len(signatures) == len(configurations) == 8
    example = configurations['C_directed']
    assert key(example) == key(dict(reversed(list(example.items()))))
    assert key(example) != key({**example, 'repair': False})
    for invalid in ({**example, 'near': 1}, {**example, 'construction': 'unknown'},
                    {**example, 'unused': True}, {**example, 'construction': {'style': 'adaptive_distance'}}):
        try:
            design(invalid, frozen_models)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Invalid proposal accepted: {invalid}')
    response = search.read(search.source('TUNE_4_10'))
    expected_params, _ = search.validate_proposal(json.dumps(response))
    assert design({**example, 'construction': response}, frozen_models)['construction'] == expected_params
    assert key({**example, 'construction': response}) == key({**example, 'construction': expected_params})
    assert key(example) == key({**example, 'construction': expected_params})
    values = {arm: Evaluation(arm, row['Q'], row['T']) for arm, row in summary['overall'].items()
              if row['failures'] == 0 and row['Q'] is not None and row['T'] is not None}
    assert len(values) == 8
    assert freeze(values.values(), capacity=2)['front'] == sorted(summary['point_frontier'],
                                                                  key=lambda arm: values[arm].gap)
    starts = ('A', 'B', 'TUNE_1_11', 'TUNE_3_09', 'C3_MEOH_15', 'SO_05')
    orders = {'all_shared_starts': [tuple(values)],
              'reveal_repaired_C_first': [starts, (*starts, panel.C), (*starts, panel.C, panel.A_REPAIR)],
              'reveal_repaired_A_first': [starts, (*starts, panel.A_REPAIR), (*starts, panel.A_REPAIR, panel.C)]}
    histories = {}
    for name, sequence in orders.items():
        snapshots = []
        for ids in sequence:
            rows = [values[arm] for arm in ids]
            single, dual = ([r.candidate_id for r in search.parents(arm, rows)] for arm in ('SO', 'PARETO'))
            snapshots.append({'available': list(ids), 'quality_parents': single, 'pareto_parents': dual,
                              'same_parent_set': set(single) == set(dual)})
        histories[name] = snapshots
    destination = panel.OUT / 'search_interface_audit.json'
    panel.write(destination, {'api_calls': 0, 'data_scope': 'historical recombination of panel mean observations',
        'protocol_sha256': panel.sha(panel.PLAN), 'panel_summary_sha256': panel.sha(summary_path),
        'candidate_specs': configurations, 'scores': {k: asdict(v) for k, v in values.items()},
        'checks': {'parameters_and_component_switches': True, 'canonical_duplicates': True,
                   'reject_invalid_configurations': True, 'same_final_front_as_panel': True},
        'replay': histories})
    return histories


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for name, rounds in audit().items():
        print(name, [(len(r['available']), r['quality_parents'], r['pareto_parents']) for r in rounds])
