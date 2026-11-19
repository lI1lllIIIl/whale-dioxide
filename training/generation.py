"""Shared generation outcome classification for collection and frozen evaluation."""
import json

from harness.runner import HarnessError, validate_message


def normalize_finish(sample):
    reason = sample.get('finish_reason')
    if reason is None:
        reason = 'stop' if sample.get('eos_reached') else 'unknown'
    normalized = {'stop':'completed', 'eos':'completed', 'length':'token_limit',
                  'max_tokens':'token_limit', 'time_limit':'time_limit', 'timeout':'time_limit',
                  'abort':'revoked', 'cancelled':'revoked', 'world_time_budget':'world_deadline',
                  'error':'failure'}.get(reason, reason)
    sample['normalized_finish_reason'] = normalized
    sample.setdefault('engine_finish_reason', sample.get('finish_reason'))
    return normalized


def output_error(sample, *, allow_text=False):
    """A complete call can survive a time/token limit; revoked output cannot."""
    reason = normalize_finish(sample)
    if rejection := sample.get('provider_rejection'):
        error = HarnessError(rejection['code'], 'Provider ended generation before accepting the call')
        error.details = dict(rejection['details'], normalized_finish_reason=reason)
        return error
    complete = not sample.get('parse_error')
    try:
        calls = validate_message(sample.get('message'))
        complete = complete and (bool(calls) or (allow_text and reason == 'completed'))
        for call in calls:
            if not isinstance(json.loads(call['function']['arguments']), dict): complete = False
    except (HarnessError, ValueError, TypeError):
        complete = False
    if reason in ('revoked', 'world_deadline', 'failure'):
        code = {'revoked':'generation_revoked', 'world_deadline':'world_time_budget',
                'failure':'generation_failure'}[reason]
    elif complete:
        return None
    else:
        code = {'token_limit':'generation_token_limit', 'time_limit':'generation_time_limit'}.get(reason, 'invalid_model_output')
    error = HarnessError(code, 'Generation did not supply an accepted complete function call; no action was executed.')
    error.details = dict(finish_reason=sample.get('finish_reason'), normalized_finish_reason=reason,
        engine_finish_reason=sample.get('engine_finish_reason'), parse_error=sample.get('parse_error'),
        generation_seconds=sample.get('generation_seconds'))
    return error
