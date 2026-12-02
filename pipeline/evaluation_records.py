"""Per-sample accounting for partial and truncated benchmark runs."""
import json
import os
from pathlib import Path

SUCCESS_STATUSES = {'evaluated', 'truncated'}


def failure_reason(error):
    detail = str(error)
    lower = detail.lower()
    if any(term in lower for term in ('out of memory', 'outofmemory', 'insufficient memory', 'failed to allocate')):
        code = 'oom'
    elif any(term in lower for term in ('exceeds allocated context', 'context limit', 'context size')):
        code = 'context_limit'
    else:
        code = 'inference_failure'
    return {'code': code, 'detail': detail}


def annotate(output, metadata, context_limit, reference_limit=127500):
    row = {**metadata, **output}
    history = metadata.get('attempt_history', []) + output.get('attempt_history', [])
    row['attempt_history'] = list({json.dumps(event, sort_keys=True): event for event in history}.values())
    metrics = output.get('metrics', {})
    evaluated = metrics.get('prompt_tokens')
    original = metadata.get('original_prompt_tokens')
    truncated = evaluated is not None and original is not None and evaluated < original
    failed = row.get('status') == 'failed'
    row.update(
        status='failed' if failed else ('truncated' if truncated else 'evaluated'),
        reason=row.get('reason') if failed else None,
        evaluated_prompt_tokens=evaluated,
        attempted_prompt_tokens=min(original, context_limit) if original is not None else None,
        truncation_requested=original > context_limit if original is not None else None,
        truncated=truncated if not failed else None,
        truncation_mode='middle' if truncated else None,
        removed_prompt_tokens=max(0, original - evaluated) if original is not None and evaluated is not None else None,
        context_limit=context_limit, reference_context_limit=reference_limit,
        settings_match_reference=context_limit == reference_limit,
        evaluation_regime='reference_context_ceiling' if context_limit == reference_limit else f'context_limit_{context_limit}_differs_from_reference_{reference_limit}',
    )
    return row


def summarize(records):
    counts = {key: 0 for key in ('total', 'evaluated', 'evaluated_untruncated', 'truncated', 'failed', 'skipped', 'pending')}
    for row in records:
        counts['total'] += 1
        status = row['status']
        if status in SUCCESS_STATUSES:
            counts['evaluated'] += 1
            counts['truncated' if status == 'truncated' else 'evaluated_untruncated'] += 1
        elif status in counts:
            counts[status] += 1
        else:
            raise ValueError(f'Unknown sample status: {status}')
    return {**counts, 'scoring_denominator': counts['evaluated'],
            'reference_settings_scoring_denominator': sum(r['status'] in SUCCESS_STATUSES and r.get('settings_match_reference', False) for r in records),
            'denominator_policy': 'Score evaluated and truncated samples only; exclude failed, skipped, and pending samples. Truncated is a subset of evaluated.',
            'complete': counts['pending'] == 0}


def aggregate_run(root):
    root = Path(root)
    inventory = root / 'evaluation_inventory.jsonl'
    if not inventory.exists():
        return
    records = [json.loads(line) for line in inventory.read_text().splitlines()]
    updated = {}
    for path in root.glob('longbench/rocket/*/*/*/evaluation_records.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            updated[(row['task'], row['sample_id'])] = row
    records = [updated.get((row['task'], row['sample_id']), row) for row in records]
    accounting = summarize(records)
    accounting['reference_context_limit'] = 127500
    accounting['context_limit'] = records[0]['context_limit'] if records else None
    accounting['settings_match_reference'] = accounting['context_limit'] == 127500
    accounting['comparison_label'] = ('Reference context ceiling' if accounting['settings_match_reference'] else
        f"Modified-context run: {accounting['context_limit']} tokens versus reference-results ceiling 127500; do not label as a reference-settings score.")
    accounting['by_task'] = {task: summarize([r for r in records if r['task'] == task]) for task in dict.fromkeys(r['task'] for r in records)}
    for name, content in [('evaluation_records.jsonl', ''.join(json.dumps(r) + '\n' for r in records)),
                          ('evaluation_accounting.json', json.dumps(accounting, indent=2) + '\n')]:
        target = root / name
        temporary = target.with_suffix('.tmp')
        temporary.write_text(content)
        temporary.replace(target)


def write_records(checkpoint_path, samples, results, metadata, context_limit):
    directory = Path(checkpoint_path).parent
    directory.mkdir(parents=True, exist_ok=True)
    by_id = {row['sample_id']: row for row in results}
    records = []
    for sample, meta in zip(samples, metadata):
        row = by_id.get(sample['sample_id'])
        if row is None:
            row = {**meta, 'sample_id': sample['sample_id'], 'status': 'pending',
                   'reason': {'code': 'not_yet_evaluated', 'detail': 'No completed inference attempt recorded.'},
                   'evaluated_prompt_tokens': None, 'truncated': None,
                   'context_limit': context_limit, 'reference_context_limit': 127500,
                   'settings_match_reference': context_limit == 127500}
        records.append(row)
    for name, content in [('evaluation_records.jsonl', ''.join(json.dumps(r) + '\n' for r in records)),
                          ('evaluation_accounting.json', json.dumps(summarize(records), indent=2) + '\n')]:
        target = directory / name
        temporary = target.with_suffix('.tmp')
        temporary.write_text(content)
        temporary.replace(target)
    root = os.environ.get('ROCKETKV_EVALUATION_ROOT')
    if root:
        aggregate_run(root)
    return records
