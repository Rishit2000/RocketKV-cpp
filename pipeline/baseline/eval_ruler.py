# Baseline RULER path: same prepare/score helpers as InfLLM, generation via C++ runner.
import logging
import os
import sys
import json
from pathlib import Path

logger = logging.getLogger("main")

# Match upstream import style when running as pipeline/baseline/main.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inf_stream_llm"))

from pipeline.inf_stream_llm.eval_ruler import prepare_data, get_eval
from eval.ruler_utils.data.synthetic.constants import write_manifest
from pipeline.runner_backend import initialize_model_tokenizer
import infllm_utils


def eval_ruler(config):
    prepare_data(config)
    eval_params = config["eval_params"]
    pipeline_params = config["pipeline_params"]
    management = config["management"]
    validation_path = f"{management['output_folder_dir']}/{eval_params['dataset']}/validation.jsonl"
    with open(validation_path, encoding="utf-8") as json_file:
        data = [json.loads(line) for line in json_file]

    seq_len = int(eval_params["max_seq_length"])
    pipeline_params["model_max_len"] = seq_len
    os.environ["ROCKETKV_CONTEXT_LEN"] = str(seq_len)

    logger.info(f"Starting RULER evaluation via {pipeline_params['method']}.")
    model, tokenizer = initialize_model_tokenizer(pipeline_params)
    preds = infllm_utils.get_pred(model, tokenizer, data, eval_params, pipeline_params)
    pred_file = os.path.join(config["management"]["output_folder_dir"], eval_params["dataset"] + ".jsonl")
    if os.path.exists(pred_file):
        os.remove(pred_file)
        logger.info(f"clear old pred file in {pred_file}")
    write_manifest(pred_file, preds)
    logger.info(f"generate pred file to {pred_file}")
    get_eval(config)
