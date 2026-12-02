"""Run resumable FP16 LongBench evaluation through the upstream task pipelines."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TASKS = ['narrativeqa', 'qasper', 'multifieldqa_en', 'hotpotqa', '2wikimqa', 'musique',
         'gov_report', 'qmsum', 'multi_news', 'trec', 'triviaqa', 'samsum',
         'passage_retrieval_en', 'passage_count', 'lcc', 'repobench-p']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=1024)
    parser.add_argument('--context-len', type=int, default=8192)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    parser.add_argument('--num-samples', type=int, help='First N examples per task; omit for the full dataset')
    args = parser.parse_args()
    if args.budget < 16 or args.context_len <= 0 or (args.num_samples is not None and args.num_samples <= 0):
        parser.error('Budget must be >=16; context length and sample count must be positive')
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_dir = output / 'eval_configs'
    config_dir.mkdir(exist_ok=True)
    env = os.environ.copy()
    env['ROCKETKV_CONTEXT_LEN'] = str(args.context_len)
    env['PYTHONUNBUFFERED'] = '1'
    env['ROCKETKV_EVALUATION_ROOT'] = str(output)
    env['ROCKETKV_INTERRUPTION_AUDIT'] = str(output / 'interruption_audit.json')
    model_path = ROOT / 'models/Llama-3.2-3B-Instruct/Llama-3.2-3B-Instruct-F16.gguf'
    env['ROCKETKV_MODEL'] = str(model_path)
    env['ROCKETKV_TOKENIZER'] = str(model_path.parent)
    state = dict(pid=os.getpid(), state='running', started_at=datetime.datetime.now().astimezone().isoformat(),
                 model='meta-llama/Llama-3.2-3B-Instruct', model_path=str(model_path), weight_type='F16', token_budget=args.budget,
                 context_len=args.context_len, reference_context_limit=127500,
                 settings_match_reference=args.context_len == 127500,
                 comparison_label=f'Context ceiling {args.context_len}; reference-results ceiling 127500',
                 tasks=args.tasks, num_samples=args.num_samples, completed_tasks=[])
    status = output / 'job_status.json'

    def save():
        temporary = status.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(status)

    save()
    model = 'Llama-3.2-3B-Instruct'
    task_root = output / 'longbench' / 'rocket' / str(args.budget) / model
    from pipeline.evaluation_records import aggregate_run
    from eval.longbench_utils.eval_long_bench import load_data
    inventory = []
    for task in args.tasks:
        task_config = json.loads((ROOT / 'config/eval_config/longbench' / f'{task}.json').read_text())['eval_params']
        for index, example in enumerate(load_data(task_config), start=1):
            skipped = args.num_samples is not None and index > args.num_samples
            inventory.append({'task': task, 'sample_id': index,
                'dataset_sample_id': example.get('_id', example.get('id', index)),
                'status': 'skipped' if skipped else 'pending',
                'reason': {'code': 'sample_limit' if skipped else 'not_yet_evaluated',
                           'detail': 'Excluded by --num-samples' if skipped else 'Task has not yet evaluated this prompt.'},
                'original_prompt_tokens': None, 'evaluated_prompt_tokens': None, 'truncated': None,
                'original_length_unavailable_reason': 'not_tokenized_sample_limit' if skipped else 'not_yet_tokenized',
                'context_limit': args.context_len, 'reference_context_limit': 127500,
                'settings_match_reference': args.context_len == 127500})
    (output / 'evaluation_inventory.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in inventory))
    state['expected_examples'] = len(inventory)
    save()
    aggregate_run(output)
    try:
        for task in args.tasks:
            state['current_task'] = task
            save()
            config = json.loads((ROOT / 'config/eval_config/longbench' / f'{task}.json').read_text())
            if args.num_samples is not None:
                config['eval_params']['num_samples'] = args.num_samples
            config_path = config_dir / f'{task}.json'
            config_path.write_text(json.dumps(config, indent=2) + '\n')
            command = [sys.executable, str(ROOT / 'pipeline/inf_stream_llm/main.py'),
                       '--method', 'rocket', '--token_budget', str(args.budget),
                       '--exp_desc', f'longbench_{task}_{model}_rocket_{args.budget}',
                       '--pipeline_config_dir', str(ROOT / f'config/pipeline_config/longbench/{model}.json'),
                       '--eval_config_dir', str(config_path),
                       '--output_folder_dir', str(task_root / task) + '/']
            try:
                subprocess.run(command, cwd=ROOT, env=env, check=True)
            except subprocess.CalledProcessError as error:
                # A task-level startup or preparation error must also account for
                # prompts that never reached the inference runner.
                aggregate_run(output)
                records = [json.loads(line) for line in (output / 'evaluation_records.jsonl').read_text().splitlines()]
                task_records = [row for row in records if row['task'] == task]
                for row in task_records:
                    if row['status'] == 'pending':
                        row.update(status='skipped', reason={'code': 'task_pipeline_failure', 'detail': str(error)})
                destination = task_root / task / 'evaluation_records.jsonl'
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(''.join(json.dumps(row) + '\n' for row in task_records))
                state.setdefault('task_errors', {})[task] = str(error)
                aggregate_run(output)
                save()
                continue
            state['completed_tasks'].append(task)
            aggregate_run(output)
            save()
            subprocess.run([sys.executable, str(ROOT / 'visualization/longbench_results_summary/long_bench_tasks_summary.py'),
                            '--output_dir', str(task_root)], cwd=ROOT, env=env, check=True)
        accounting = json.loads((output / 'evaluation_accounting.json').read_text())
        unexpected_skips = any(row['status'] == 'skipped' and row.get('reason', {}).get('code') != 'sample_limit'
            for row in [json.loads(line) for line in (output / 'evaluation_records.jsonl').read_text().splitlines()])
        state['state'] = 'complete_with_failures' if accounting['failed'] or unexpected_skips or state.get('task_errors') else 'complete'
        state.pop('current_task', None)
    except BaseException as error:
        state.update(state='failed', error=str(error))
        aggregate_run(output)
        records = [json.loads(line) for line in (output / 'evaluation_records.jsonl').read_text().splitlines()]
        for row in records:
            if row['status'] == 'pending':
                row.update(status='skipped', reason={'code': 'evaluation_aborted', 'detail': str(error)})
        for task in args.tasks:
            destination = task_root / task / 'evaluation_records.jsonl'
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(''.join(json.dumps(row) + '\n' for row in records if row['task'] == task))
        aggregate_run(output)
        raise
    finally:
        state['updated_at'] = datetime.datetime.now().astimezone().isoformat()
        save()


if __name__ == '__main__':
    main()
