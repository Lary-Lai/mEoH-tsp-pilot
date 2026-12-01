"""Translate an LLM JSON response into a strictly validated candidate."""
import json


def parse_candidate(content, normalize):
    """Accept the documented candidate keys and the observed JSON-mode marker."""
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError('Candidate response must be a JSON object')
    removed_json_mode_marker = payload.get('type') == 'json_object'
    if removed_json_mode_marker:
        del payload['type']
    return normalize(payload), removed_json_mode_marker
