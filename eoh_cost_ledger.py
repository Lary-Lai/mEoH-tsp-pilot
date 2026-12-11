"""Rehearse an equal-cost ledger without an API or solver."""

import argparse
import json
from pathlib import Path


RESOURCES = ('requests', 'input_tokens', 'output_tokens', 'billing_units',
             'eval_slots', 'eval_attempts', 'eval_ms')
ARMS = ('ordinary_generation', 'quality_only_eoh', 'quality_time_eoh')


class BudgetExceeded(ValueError):
    pass


def units(value):
    if type(value) is not int or value < 0:
        raise ValueError(f'Expected a non-negative integer, got {value!r}')
    return value


class Ledger:
    def __init__(self, limits, input_price, output_price):
        if set(limits) != set(RESOURCES):
            raise ValueError('Budget must define all resources')
        self.limits = {key: units(value) for key, value in limits.items()}
        self.input_price, self.output_price = units(input_price), units(output_price)
        self.used = dict.fromkeys(RESOURCES, 0)
        self.events = {}
        self.attempts = {}
        self.evaluated = {}
        self.slotted = set()
        self.overflow = {}

    def usage(self, input_tokens, output_tokens):
        a, b = units(input_tokens), units(output_tokens)
        return {'input_tokens': a, 'output_tokens': b,
                'billing_units': self.input_price * a + self.output_price * b}

    def take(self, charges):
        if self.overflow:
            raise BudgetExceeded('Actual overrun requires audit before more dispatch')
        exceeds = [k for k, v in charges.items() if self.used[k] + v > self.limits[k]]
        if exceeds:
            raise BudgetExceeded(', '.join(exceeds))
        for k, v in charges.items():
            self.used[k] += v

    def open_attempt(self, event):
        kind = event['kind']
        retry = event.get('retry_of')
        prior = self.attempts.get(retry)
        if retry and (not prior or prior['kind'] != kind or prior['status'] not in ('failed', 'timeout', 'invalid')):
            raise ValueError('Retry requires a completed failed attempt of the same kind')
        if kind == 'api':
            reservation = self.usage(event['input_upper'], event['output_upper'])
            charges = {'requests': 1, **reservation}
        elif kind == 'eval':
            key = event['candidate_key']
            if retry and prior['key'] != key:
                raise ValueError('Evaluation retry changed the candidate key')
            if key in self.slotted and not retry:
                raise ValueError('Previously charged key requires a retry or explicit cache reuse')
            reservation = {'eval_ms': units(event['ms_upper'])}
            charges = {'eval_slots': int(key not in self.slotted), 'eval_attempts': 1, **reservation}
        else:
            raise ValueError(f'Unknown attempt type: {kind}')
        self.take(charges)
        if kind == 'eval':
            self.slotted.add(key)
        self.attempts[event['id']] = {'kind': kind, 'key': event.get('candidate_key'),
                                      'reservation': reservation, 'status': 'pending'}

    def close_attempt(self, event):
        attempt = self.attempts[event['attempt_id']]
        if attempt['status'] != 'pending':
            raise ValueError('Attempt already settled')
        status = event['status']
        if status not in ('ok', 'failed', 'invalid', 'timeout'):
            raise ValueError(f'Unknown outcome: {status}')
        reserved = attempt['reservation']
        measured = event.get('actual')
        if measured is None:
            actual = reserved.copy()
        elif attempt['kind'] == 'api':
            actual = self.usage(measured['input_tokens'], measured['output_tokens'])
        else:
            actual = {'eval_ms': units(measured['eval_ms'])}
        for k, value in actual.items():
            self.used[k] += value - reserved[k]
            if self.used[k] > self.limits[k] or value > reserved[k]:
                self.overflow[event['attempt_id']] = 'reported usage exceeded budget or dispatch reservation'
        attempt.update(status=status, metered=measured is not None, charged=actual)
        if attempt['kind'] == 'eval' and status == 'ok':
            self.evaluated[attempt['key']] = event['attempt_id']

    def cache(self, event):
        if self.evaluated.get(event['candidate_key']) != event['source_attempt_id']:
            raise ValueError('Cache did not identify an accepted evaluation of the same key')
        self.take({'eval_slots': 1})

    def apply(self, event):
        key = event['id']
        if key in self.events:
            if self.events[key] != event:
                raise ValueError('Conflicting event ID')
            return
        action = event['action']
        if action == 'open':
            self.open_attempt(event)
        elif action == 'settle':
            self.close_attempt(event)
        elif action == 'cache':
            self.cache(event)
        else:
            raise ValueError(f'Unknown event action: {action}')
        self.events[key] = event.copy()

    def snapshot(self):
        return {'used': self.used.copy(), 'outstanding': [k for k, v in self.attempts.items()
                                                            if v['status'] == 'pending'],
                'charged_upper_without_usage': [k for k, v in self.attempts.items()
                                                if v.get('metered') is False],
                'overflow': self.overflow.copy(), 'events': len(self.events)}


def rehearse():
    limits = dict(zip(RESOURCES, (4, 620, 240, 3500, 3, 3, 7800)))
    rates = (2, 8)
    events = [
        {'id': 'request1', 'action': 'open', 'kind': 'api', 'input_upper': 160, 'output_upper': 80},
        {'id': 'response1', 'action': 'settle', 'attempt_id': 'request1', 'status': 'ok',
         'actual': {'input_tokens': 135, 'output_tokens': 55}},
        {'id': 'request2', 'action': 'open', 'kind': 'api', 'input_upper': 155, 'output_upper': 70},
        {'id': 'response2', 'action': 'settle', 'attempt_id': 'request2', 'status': 'invalid',
         'actual': {'input_tokens': 148, 'output_tokens': 30}},
        {'id': 'request3', 'action': 'open', 'kind': 'api', 'input_upper': 155, 'output_upper': 65},
        {'id': 'response3', 'action': 'settle', 'attempt_id': 'request3', 'status': 'timeout'},
        {'id': 'request4', 'action': 'open', 'kind': 'api', 'retry_of': 'request3',
         'input_upper': 155, 'output_upper': 55},
        {'id': 'response4', 'action': 'settle', 'attempt_id': 'request4', 'status': 'ok',
         'actual': {'input_tokens': 149, 'output_tokens': 42}},
        {'id': 'eval1', 'action': 'open', 'kind': 'eval', 'candidate_key': 'specA:mapsA', 'ms_upper': 3000},
        {'id': 'graded1', 'action': 'settle', 'attempt_id': 'eval1', 'status': 'failed',
         'actual': {'eval_ms': 1550}},
        {'id': 'eval2', 'action': 'open', 'kind': 'eval', 'candidate_key': 'specA:mapsA',
         'retry_of': 'eval1', 'ms_upper': 3000},
        {'id': 'graded2', 'action': 'settle', 'attempt_id': 'eval2', 'status': 'ok',
         'actual': {'eval_ms': 2060}},
        {'id': 'reuse1', 'action': 'cache', 'candidate_key': 'specA:mapsA', 'source_attempt_id': 'eval2'},
        {'id': 'eval3', 'action': 'open', 'kind': 'eval', 'candidate_key': 'specB:mapsA', 'ms_upper': 3200},
        {'id': 'graded3', 'action': 'settle', 'attempt_id': 'eval3', 'status': 'ok',
         'actual': {'eval_ms': 2590}},
    ]

    def replay(source):
        ledger = Ledger(limits, *rates)
        for event in source:
            ledger.apply(event)
        return ledger

    def must_refuse(ledger, event, error):
        before = ledger.snapshot()
        try:
            ledger.apply(event)
        except error:
            assert before == ledger.snapshot()
        else:
            raise AssertionError(f'Should reject {event}')

    ledger = replay(events)
    expected = dict(zip(RESOURCES, (4, 587, 192, 2710, 3, 3, 6200)))
    assert ledger.used == expected and ledger.snapshot()['charged_upper_without_usage'] == ['request3']
    restored = replay(json.loads(json.dumps(events[:11])))
    assert restored.snapshot()['outstanding'] == ['eval2']
    for event in events[10:]:
        restored.apply(event)
    assert restored.snapshot() == ledger.snapshot()
    must_refuse(restored, {**events[0], 'input_upper': 0}, ValueError)
    must_refuse(restored, {**events[0], 'id': 'request5'}, BudgetExceeded)
    must_refuse(restored, {**events[8], 'id': 'eval4', 'candidate_key': 'specC:mapsA'}, BudgetExceeded)
    must_refuse(restored, {**events[12], 'id': 'reuse2'}, BudgetExceeded)
    must_refuse(restored, {**events[12], 'id': 'bad_cache', 'candidate_key': 'wrong:maps'}, ValueError)
    overflow = replay([events[0]])
    overflow.apply({**events[1], 'actual': {'input_tokens': 161, 'output_tokens': 50}})
    assert overflow.used['input_tokens'] == 161 and overflow.overflow
    must_refuse(overflow, {**events[0], 'id': 'after_overrun'}, BudgetExceeded)
    return {
        'status': 'passed', 'simulated_only': True, 'actual_api_calls': 0,
        'accounting_units': {'billing_units': 'simulated integer units, not currency',
                             'eval_ms': 'local evaluation compute milliseconds'},
        'limits_per_arm': limits, 'arm_snapshots': {arm: replay(events).snapshot() for arm in ARMS},
        'events_per_arm_replay_example': events, 'overflow_case': overflow.snapshot(),
        'accepted_checks': ['pre-dispatch caps', 'invalid responses charged', 'retry costs charged',
                            'unknown usage charged at reservation', 'cache records slot without local compute',
                            'resume and duplicate IDs', 'actual overrun recorded and blocks further dispatch'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = rehearse()
    temp = args.output.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(args.output)
    print('Simulated cost-ledger acceptance passed. Actual API calls: 0.')
