# TimesTransfer

Code and results for the master's thesis *Transfer learning in time series modeling*. The thesis studies ways of improving the time-series foundation model TimesFM 2.5: combining its forecasts with those of Chronos-2, TabPFN-TS and statistical models, changing its input (context length, differencing), and LoRA fine-tuning. All methods are evaluated on the same tasks with rolling-origin evaluation.

## Repository layout

| Path | Contents |
|---|---|
| `src/timestransfer/` | Data loading, rolling-origin splits, model runners, metrics, combination rules and analyses |
| `configs/` | Experiment configurations (tasks, windows, models, pinned checkpoint revisions) |
| `scripts/` | Forecasting runs and analyses |
| `finetune/` | LoRA fine-tuning of TimesFM 2.5 and Chronos-2, and inference timing (separate environment) |
| `results/` | Forecasts, metrics, run records and analysis tables |
| `tests/`, `finetune/tests/` | Unit tests |

## Results by thesis stage

| Stage | Configuration | Results |
|---|---|---|
| Benchmark | `configs/experiment.yaml` | `results/benchmark/` |
| Sensitivity of TimesFM to its inference settings | `configs/timesfm_tuning.yaml` | `results/timesfm_tuning/` |
| Combination study | `configs/combination.yaml` | `results/combination/`, `results/combination_stats/`, `results/extras/combination/analysis/` |
| Context length study | `configs/timesfm_config.yaml` | `results/timesfm_config/`, `results/extras/timesfm_config/analysis/` |
| Differencing study | `configs/differencing.yaml` | `results/differencing/` |
| Fine-tuning | `configs/combination.yaml`, `finetune/` | `results/finetune/` |
| Joint comparison | – | `results/strategy_comparison/` |
| Check without the tasks found in the pretraining data | – | `results/pretraining_overlap/`, `results/strategy_comparison_no_overlap/` |
| Series features (benchmark) | `configs/experiment.yaml` | `results/extras/analysis/` |

Forecast files are stored per task and model (`forecasts/<task>__<model>.parquet`). The forecasts of the context length study and of fine-tuning are stored without their quantile columns. `results/finetune/` also holds the trained adapters and the run records of the preliminary runs that chose the learning rate of TimesFM (`results/finetune/pilot/`).

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). The fine-tuning code has its own environment because it needs a newer `transformers`.

```bash
uv sync
uv run pytest
(cd finetune && uv sync && uv run pytest)
```

The datasets are downloaded on first use through `datasetsforecast` (M4 Hourly and the LongHorizon2 archive) into `data/`. The checkpoints of TimesFM 2.5 and Chronos-2 are downloaded from the Hugging Face Hub at the revisions pinned in the configurations; TabPFN-TS downloads its checkpoint on first use.

## Reproducing the results

The forecasting runs write to the git-ignored `outputs/` tree. `results/` holds their outputs, so the analyses can be rerun without a GPU:

```bash
uv run python scripts/archive_results.py restore   # results/ -> outputs/
```

The analyses, in the order in which they depend on each other (each script documents its inputs and outputs):

```bash
uv run python scripts/run_combination.py --name fm --members timesfm_2p5 chronos2 tabpfn_ts
uv run python scripts/run_combination_analysis.py
uv run python scripts/run_residual_analysis.py
bash scripts/run_timesfm_config_selection.sh
uv run python scripts/run_config_analysis.py
uv run python scripts/run_strategy_comparison.py
uv run python scripts/run_strategy_comparison.py --outputs-dir outputs/strategy_comparison_no_overlap --exclude-datasets traffic_h48 ili_h48
uv run python scripts/analyse_weight_stability.py
uv run python scripts/analyze_series.py --metric smape
```

The forecasting runs, the fine-tuning and the timing need a GPU (all were run on one NVIDIA RTX A5000 with 24 GB):

```bash
uv run python scripts/run_benchmark.py --config configs/experiment.yaml      # benchmark
uv run python scripts/run_benchmark.py --config configs/timesfm_tuning.yaml  # inference settings of TimesFM
uv run python scripts/run_benchmark.py --config configs/combination.yaml     # members of the combination study
uv run python scripts/run_benchmark.py --config configs/combination.yaml --models seasonal_naive auto_ets auto_theta --outputs-dir outputs/combination_stats
uv run python scripts/run_benchmark.py --config configs/timesfm_config.yaml  # context lengths
uv run python scripts/run_benchmark.py --config configs/differencing.yaml    # differenced forecasts
finetune/.venv/bin/python finetune/train_lora.py --outputs-dir outputs/finetune/timesfm_lora_v2 --inference-contexts 1024 16256 --seed 0
finetune/.venv/bin/python finetune/chronos2_ft.py --outputs-dir outputs/finetune/chronos2_lora_c2048 --context 2048 --inference-contexts 2048 8192
finetune/.venv/bin/python finetune/measure_inference.py                      # inference times
uv run python finetune/measure_inference.py --strategies tabpfn             # inference times of TabPFN-TS
```

The fine-tuning runs of seeds 1 and 2 use `--seed 1` and `--seed 2` with the output folders `timesfm_lora_seed1` and `timesfm_lora_seed2`. The arguments of every fine-tuning run are recorded in its run record in `results/finetune/`.

Two checks run without a GPU:

```bash
finetune/.venv/bin/python finetune/check_equivalence.py     # Transformers vs. timesfm implementation of TimesFM 2.5
uv run python scripts/check_pretraining_overlap.py          # overlap of the tasks with the pretraining data
```

## Notes on this release

This repository is a snapshot of the code and results used for the thesis. The run records in `results/` give the commit of the development repository from which each run was made; that history is not published, and the working-tree listings were removed from the run records. The code was reduced to what produces the results reported in the thesis, and `results/` contains only those results and the files from which they are computed. The analysis tables in `results/` were regenerated with the reduced code from the archived forecasts and are identical to those of the development repository. The benchmark configuration originally also contained a TabPFN-TS v3.5 variant, which failed at the license check of its checkpoint and produced no forecasts; it was removed from the configuration, and its failure records remain in `results/benchmark/`.

## License

The code is released under the MIT License (`LICENSE`). The results in `results/` are released under CC BY 4.0 (`results/LICENSE`), except for the observed values of the datasets they contain (the `y_true` columns of the forecast files), which remain subject to the terms of the original datasets.
