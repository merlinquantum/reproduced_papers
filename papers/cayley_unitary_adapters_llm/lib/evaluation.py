"""Zero-shot benchmark evaluation with lm-evaluation-harness, offline.

The paper evaluates every benchmark zero-shot with lm-evaluation-harness
(Methods, "Benchmark evaluation"): WikiText word perplexity, LAMBADA (OpenAI)
perplexity, BoolQ accuracy, HellaSwag normalised accuracy, plus MMLU,
TriviaQA and GSM8K. We load lm-eval's own task definitions (prompts, metrics,
filters) from the installed package and only redirect their datasets to the
verified local parquet copies under ``data/cayley_unitary_adapters_llm/``,
so no network access is needed and the dataset revisions are pinned.

Deviations from the stock tasks (all for offline / zero-shot use):

* BoolQ is read from ``google/boolq`` (``answer`` bool) and mapped to lm-eval's
  ``label`` field; the stock task reads a third-party SuperGLUE copy with the
  same 3,270 validation questions.
* MMLU is evaluated as its 57 lm-eval subject tasks over the ``all`` parquet,
  each filtered to its subject; the aggregate is the size-weighted mean
  (lm-eval's group aggregation) and the unweighted subject mean.
* GSM8K is forced to zero-shot (stock task is 5-shot), as the paper states
  every benchmark is zero-shot.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from torch import nn
from transformers import PreTrainedTokenizerBase

from .config_access import require, require_choice

logger = logging.getLogger(__name__)

SUPPORTED_TASKS = (
    "wikitext",
    "lambada_openai",
    "boolq",
    "hellaswag",
    "mmlu",
    "triviaqa",
    "gsm8k",
)
WIKITEXT_SPLITS = ("test", "validation")


def _lm_eval_task_dir() -> Path:
    import lm_eval

    return Path(lm_eval.__file__).resolve().parent / "tasks"


def _load_stock_config(relative_yaml: str) -> dict:
    from lm_eval.utils import load_yaml_config

    return load_yaml_config(yaml_path=str(_lm_eval_task_dir() / relative_yaml))


def _redirect(config: dict, data_files: dict[str, str]) -> dict:
    config = dict(config)
    config.pop("tag", None)
    config["dataset_path"] = "parquet"
    config["dataset_name"] = None
    config["dataset_kwargs"] = {"data_files": data_files}
    return config


def _boolq_process_docs(dataset):
    return dataset.map(lambda doc: {"label": int(bool(doc["answer"]))})


def _mmlu_subject_filter(subject: str):
    def process_docs(dataset):
        return dataset.filter(lambda doc: doc["subject"] == subject)

    return process_docs


def build_task_configs(
    task_names: list[str], paper_dir: Path, wikitext_split: str
) -> list[dict]:
    """lm-eval task config dicts pointing at the local parquet files.

    Parameters
    ----------
    task_names : list of str
        Names from :data:`SUPPORTED_TASKS`.
    paper_dir : pathlib.Path
        ``<data_root>/cayley_unitary_adapters_llm``.
    wikitext_split : {"test", "validation"}
        Split used for WikiText (validation is used for hyper-parameter
        selection, test for reported numbers).

    Returns
    -------
    list of dict
        Task configs accepted by ``lm_eval.simple_evaluate``.
    """
    unknown = set(task_names) - set(SUPPORTED_TASKS)
    if unknown:
        raise ValueError(
            f"Unsupported evaluation tasks {sorted(unknown)}; use {SUPPORTED_TASKS}"
        )
    if wikitext_split not in WIKITEXT_SPLITS:
        raise ValueError(f"wikitext_split must be one of {WIKITEXT_SPLITS}")
    bench = paper_dir / "eval_benchmarks"

    def existing(path: Path) -> str:
        if not path.exists():
            raise FileNotFoundError(f"Evaluation data missing: {path}")
        return str(path)

    configs: list[dict] = []
    for name in task_names:
        if name == "wikitext":
            config = _redirect(
                _load_stock_config("wikitext/wikitext.yaml"),
                {
                    "test": existing(
                        paper_dir
                        / "wikitext-2-raw-v1"
                        / "wikitext-2-raw-v1"
                        / f"wikitext-2-raw-v1-{wikitext_split}.parquet"
                    )
                },
            )
            config.pop("training_split", None)
            config.pop("validation_split", None)
            config["test_split"] = "test"
            config["task"] = f"wikitext_{wikitext_split}"
            configs.append(config)
        elif name == "lambada_openai":
            configs.append(
                _redirect(
                    _load_stock_config("lambada/lambada_openai.yaml"),
                    {
                        "test": existing(
                            bench
                            / "lambada_openai"
                            / "default"
                            / "test"
                            / "default.parquet"
                        )
                    },
                )
            )
        elif name == "boolq":
            config = _redirect(
                _load_stock_config("super_glue/boolq/default.yaml"),
                {
                    "validation": existing(
                        bench / "boolq" / "data" / "validation-00000-of-00001.parquet"
                    )
                },
            )
            config.pop("training_split", None)
            config["process_docs"] = _boolq_process_docs
            configs.append(config)
        elif name == "hellaswag":
            config = _redirect(
                _load_stock_config("hellaswag/hellaswag.yaml"),
                {
                    "validation": existing(
                        bench
                        / "hellaswag"
                        / "data"
                        / "validation-00000-of-00001.parquet"
                    )
                },
            )
            config.pop("training_split", None)
            configs.append(config)
        elif name == "mmlu":
            files = {
                "test": existing(
                    bench / "mmlu" / "all" / "test-00000-of-00001.parquet"
                ),
                "dev": existing(bench / "mmlu" / "all" / "dev-00000-of-00001.parquet"),
            }
            for yaml_path in sorted(
                (_lm_eval_task_dir() / "mmlu" / "default").glob("mmlu_*.yaml")
            ):
                stock = _load_stock_config(
                    str(yaml_path.relative_to(_lm_eval_task_dir()))
                )
                subject = stock["dataset_name"]
                config = _redirect(stock, files)
                config["process_docs"] = _mmlu_subject_filter(subject)
                configs.append(config)
        elif name == "triviaqa":
            config = _redirect(
                _load_stock_config("triviaqa/default.yaml"),
                {
                    "validation": existing(
                        bench
                        / "triviaqa_rc_nocontext"
                        / "rc.nocontext"
                        / "validation-00000-of-00001.parquet"
                    )
                },
            )
            config.pop("training_split", None)
            configs.append(config)
        elif name == "gsm8k":
            config = _redirect(
                _load_stock_config("gsm8k/gsm8k.yaml"),
                {
                    "test": existing(
                        bench / "gsm8k" / "main" / "test-00000-of-00001.parquet"
                    )
                },
            )
            config.pop("training_split", None)
            config.pop("fewshot_split", None)
            config["num_fewshot"] = 0
            configs.append(config)
    for config in configs:
        # lm-eval needs a printable alias for config-dict tasks.
        config["task_alias"] = config["task"]
    return configs


def _numeric_metrics(task_results: dict) -> dict[str, float]:
    metrics = {}
    for key, value in task_results.items():
        if key == "alias" or not isinstance(value, (int, float)):
            continue
        metrics[key.replace(",none", "")] = float(value)
    return metrics


# lm-eval 0.4.9 computes log_softmax, and sums each request's token
# log-likelihoods, in the logits' dtype unless ``softmax_dtype`` is given. With a
# bfloat16 Llama (whose logits stay bfloat16) a ~4,000-token WikiText window
# totals ~-3,000 nats, where bfloat16 can only represent steps of 16 nats, so
# adapter, training and QPU-noise effects vanish from the score. "float32" removes
# that rounding; "model" keeps lm-eval's default for protocol comparisons.
SOFTMAX_DTYPES = {"float32": "float32", "model": None}


def evaluate_benchmarks(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    paper_dir: Path,
    eval_cfg: dict,
) -> dict[str, dict[str, float]]:
    """Run the configured lm-eval tasks on an in-memory model.

    Parameters
    ----------
    model : torch.nn.Module
        Hugging Face causal LM (adapters inserted or not), already on device.
    tokenizer : transformers.PreTrainedTokenizerBase
        Its tokenizer.
    paper_dir : pathlib.Path
        Paper data directory.
    eval_cfg : dict
        ``evaluation`` block: ``tasks``, ``wikitext_split``, ``limit``
        (None = full task), ``batch_size``, ``max_length`` (None = lm-eval
        default, the model's ``max_position_embeddings``), ``softmax_dtype``
        (``"float32"`` or ``"model"``; see ``SOFTMAX_DTYPES``).

    Returns
    -------
    dict
        ``task -> {metric -> value}``; MMLU subjects are folded into ``mmlu``
        with ``acc`` (size-weighted) and ``acc_subject_mean``.
    """
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from lm_eval import simple_evaluate
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.models.huggingface import HFLM

    task_names = list(require(eval_cfg, "tasks"))
    configs = build_task_configs(
        task_names, paper_dir, require(eval_cfg, "wikitext_split")
    )
    # lm-eval 0.4.9 pops "task" from config dicts before building the task,
    # leaving task_name=None and breaking result aggregation; building the
    # ConfigurableTask objects here keeps the names.
    tasks = [ConfigurableTask(config=config) for config in configs]
    wrapped = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=int(require(eval_cfg, "batch_size")),
        max_length=require(eval_cfg, "max_length"),
        softmax_dtype=SOFTMAX_DTYPES[
            require_choice(eval_cfg, "softmax_dtype", tuple(SOFTMAX_DTYPES))
        ],
    )
    output = simple_evaluate(
        model=wrapped,
        tasks=tasks,
        limit=require(eval_cfg, "limit"),
        bootstrap_iters=0,
        log_samples=False,
        random_seed=0,
        numpy_random_seed=1234,
        torch_random_seed=1234,
        fewshot_random_seed=1234,
    )
    results: dict[str, dict[str, float]] = {}
    mmlu_correct = 0.0
    mmlu_total = 0
    mmlu_subject_accs = []
    for task_name, task_results in output["results"].items():
        metrics = _numeric_metrics(task_results)
        if task_name.startswith("mmlu_"):
            size = int(output["n-samples"][task_name]["effective"])
            mmlu_correct += metrics["acc"] * size
            mmlu_total += size
            mmlu_subject_accs.append(metrics["acc"])
            continue
        results[task_name] = metrics
    if mmlu_total:
        results["mmlu"] = {
            "acc": mmlu_correct / mmlu_total,
            "acc_subject_mean": sum(mmlu_subject_accs) / len(mmlu_subject_accs),
            "n_questions": float(mmlu_total),
        }
    return results
