# MIT License / NVIDIA License headers retained from NVlabs/RocketKV eval_ruler.py.
#
# Modified for RocketKV-cpp: generation uses infllm_utils.get_pred -> C++ runner.
# Data prep and scoring still call upstream eval/ruler_utils scripts.

import logging
import os
import subprocess
import json
from pathlib import Path

logger = logging.getLogger("main")

from eval.ruler_utils.data.synthetic.constants import write_manifest
import infllm_utils
import inf_llm
from pipeline.runner_backend import resolve_tokenizer_dir, resolve_model_path


def _tokenizer_path_for_prepare(pipeline_params):
    model_path = resolve_model_path(pipeline_params)
    tokenizer_dir = resolve_tokenizer_dir(pipeline_params, model_path)
    if Path(tokenizer_dir).exists():
        return str(tokenizer_dir)
    return pipeline_params["tokenizer_name"]


def prepare_data(config):
    eval_params = config["eval_params"]
    pipeline_params = config["pipeline_params"]
    management = config["management"]
    script = "eval/ruler_utils/data/prepare.py"
    command = [
        os.environ.get("PYTHON", sys_executable()),
        script,
        "--save_dir", management["output_folder_dir"],
        "--benchmark", eval_params["benchmark"],
        "--task", eval_params["dataset"],
        "--tokenizer_path", _tokenizer_path_for_prepare(pipeline_params),
        "--tokenizer_type", "hf",
        "--max_seq_length", str(eval_params["max_seq_length"]),
        "--model_template_type", pipeline_params["chat_template"],
        "--num_samples", str(eval_params["num_samples"]),
    ]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print("Output:")
    print(result.stdout)
    if result.stderr:
        print(result.stderr)


def sys_executable():
    import sys
    return sys.executable


def get_eval(config):
    eval_params = config["eval_params"]
    management = config["management"]
    script = "eval/ruler_utils/eval/evaluate.py"
    command = [
        os.environ.get("PYTHON", sys_executable()),
        script,
        "--data_dir", management["output_folder_dir"],
        "--benchmark", eval_params["benchmark"],
    ]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print("Output:")
    print(result.stdout)
    if result.stderr:
        print(result.stderr)


def eval_ruler(config):
    prepare_data(config)
    eval_params = config["eval_params"]
    pipeline_params = config["pipeline_params"]
    management = config["management"]
    validation_path = f"{management['output_folder_dir']}/{eval_params['dataset']}/validation.jsonl"
    with open(validation_path, encoding="utf-8") as json_file:
        data = [json.loads(line) for line in json_file]

    # Size the C++ runner context window to this RULER sequence length.
    seq_len = int(eval_params["max_seq_length"])
    pipeline_params["model_max_len"] = seq_len
    os.environ["ROCKETKV_CONTEXT_LEN"] = str(seq_len)

    logger.info(f"Starting RULER evaluation via {pipeline_params['method']}.")
    model, tokenizer = inf_llm.initialize_model_tokenizer(pipeline_config=pipeline_params)
    preds = infllm_utils.get_pred(model, tokenizer, data, eval_params, pipeline_params)
    pred_file = os.path.join(config["management"]["output_folder_dir"], eval_params["dataset"] + ".jsonl")
    if os.path.exists(pred_file):
        os.remove(pred_file)
        logger.info(f"clear old pred file in {pred_file}")
    write_manifest(pred_file, preds)
    logger.info(f"generate pred file to {pred_file}")
    get_eval(config)
