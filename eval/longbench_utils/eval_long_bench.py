# MIT License

# Copyright (c) 2024 jiayi yuan

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import os
import json
import argparse
import numpy as np

from datasets import load_dataset, load_from_disk
from .metrics import (
    qa_f1_score,
    rouge_zh_score,
    qa_f1_zh_score,
    rouge_score,
    classification_score,
    retrieval_score,
    retrieval_zh_score,
    count_score,
    code_sim_score,
)

dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}

def load_data(config):
    dataset_dir = f'{config["dataset_path"]}/{config["dataset"]}'
    if os.path.isdir(dataset_dir):
        return load_from_disk(dataset_dir)

    # RocketKV-cpp fallback: JSONL produced by scripts/dataset_prep/download_longbench.py
    jsonl_candidates = [
        f'{config["dataset_path"]}/{config["dataset"]}.jsonl',
        f'data/longbench/{config["dataset"]}.jsonl',
        f'dataset/longbench/{config["dataset"]}.jsonl',
    ]
    for path in jsonl_candidates:
        if os.path.isfile(path):
            rows = []
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            return rows
    raise FileNotFoundError(
        f'LongBench dataset not found for {config["dataset"]}. '
        f'Expected HF disk dir at {dataset_dir} or a JSONL fallback.'
    )


def scorer(dataset, predictions, answers, all_classes):
    if not predictions:
        return None, []
    total_score = 0.
    raw_results = []
    for (prediction, ground_truths) in zip(predictions, answers):
        score = 0.
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip('\n').split('\n')[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction, ground_truth, all_classes=all_classes))
        total_score += score
        raw_results.append({
            'answers': prediction, 
            'score': score
            })

    return round(100 * total_score / len(predictions), 2), raw_results

def eval(pred_dir, model, eval_params):
    scores = dict()
    path = os.path.join(pred_dir, "pred", f"{model}/")
    all_files = os.listdir(path)
    print("Evaluating on:", all_files)
    for filename in all_files:
        if not filename.endswith("jsonl"):
            continue
        predictions, answers, lengths = [], [], []
        records = []
        all_classes = None
        dataset = eval_params['dataset']
        with open(f"{path}{filename}", "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                records.append(data)
                if data.get('status', 'evaluated') not in {'evaluated', 'truncated'}:
                    continue
                if data.get('pred') is None:
                    raise ValueError('Evaluated sample has no prediction')
                predictions.append(data["pred"])
                answers.append(data["answers"])
                all_classes = data["all_classes"]
                if "length" in data:
                    lengths.append(data["length"])

        score, raw_results = scorer(dataset, predictions, answers, all_classes)
        scores[dataset2metric[dataset].__name__] = score
        from pipeline.evaluation_records import summarize
        accounting = summarize([{**r, 'status': r.get('status', 'evaluated')} for r in records])
        accounting['context_limit'] = records[0].get('context_limit') if records else None
        accounting['reference_context_limit'] = 127500
        accounting['settings_match_reference'] = accounting['context_limit'] == 127500
        accounting['score'] = score
        accounting['metric'] = dataset2metric[dataset].__name__
        with open(os.path.join(pred_dir, 'scoring_accounting.json'), 'w') as handle:
            json.dump(accounting, handle, indent=2)
        scored = iter(raw_results)
        raw_results = []
        for record in records:
            result = next(scored) if record.get('status', 'evaluated') in {'evaluated', 'truncated'} else {'answers': None, 'score': None}
            result.update({key: record.get(key) for key in ('sample_id', 'reason', 'original_prompt_tokens',
                'evaluated_prompt_tokens', 'truncated', 'context_limit', 'reference_context_limit', 'settings_match_reference')})
            result['status'] = record.get('status', 'evaluated')
            raw_results.append(result)

    out_path = f"{pred_dir}/pred/{model}/result.json"
    with open(out_path, "w") as f:
        json.dump(scores, f, ensure_ascii=False, indent=4)

    return scores, raw_results
