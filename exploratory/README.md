# Rerun the exploratory experiments

The scripts generate new model measurements from the pinned checkpoints. The evidence ZIP supplies the frozen prompts and, for the name rankings, the original fitted probe weights. The main Qwen readout has its own GPU rerun cell at the end of the notebook.

Use Python 3.11 or newer, a CUDA-enabled PyTorch installation, NumPy, Transformers with Gemma 4 support, and Accelerate. These runners use bfloat16. The original jobs used one L40S per run. Gemma and Ministral require room for their larger checkpoints. The [Gemma loader](https://huggingface.co/google/gemma-4-12B-it) and [Ministral BF16 loader](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512#transformers-bf16) follow their model cards. If Hugging Face requires authentication for a checkpoint, sign in with an account that can access it.

From the repository root, extract the release asset and give each run a new output directory.

```sh
unzip fpa_colab_data_v2.zip
python exploratory/cache_swap.py data runs/cache
python exploratory/name_ranking.py data qwen runs/rank-qwen
python exploratory/name_ranking.py data base runs/rank-base
python exploratory/name_ranking.py data gemma runs/rank-gemma
python exploratory/name_ranking.py data ministral runs/rank-ministral
python exploratory/self_report.py runs/self-report
```

| Runner | What it regenerates | What to compare against in the ZIP |
| --- | --- | --- |
| `cache_swap.py` | Refits the layerwise directions from the 304 training prompts, runs cache checks on six pilot scenes, and runs the three swaps on the original 137 scenes. Writes `name_vectors.npy`, `pilot.jsonl`, and `main.jsonl`. | `data/cache_complement_margins.jsonl` |
| `name_ranking.py` | Extracts fresh activations for the frozen ranking prompts and applies the saved probe weights. Writes `acts.npy` and `report.json` with per-context ranks and reassignment results. | `data/name_ranking/{qwen,gemma,ministral}/` and `data/base/default_acts.npy` |
| `self_report.py` | Samples 480 answers from the two Qwen checkpoints using the original questions, prompt formats, decoding settings, and seeds. Writes `answers.jsonl`. | `data/self_reports.jsonl` |

The notebook's causal and self-report table code can read the regenerated JSONL files. Use a separate copy of the extracted data if you want to substitute them for the saved measurements. For name rankings, compare the new JSON reports directly with the archived reports. Fitting the Gemma and Ministral probes from scratch and rerunning the separate introductions pilots are outside these commands.

Checkpoint revisions are pinned in the code. Hardware, PyTorch and Transformers builds, and sampling kernels can affect numerical or token-level agreement. The original job outputs in the ZIP remain the reference for the notebook.

Release checks covered the frozen inputs, archived ranking results, generation seed schedule, and cache editing on a small CPU model. A full GPU run of these portable commands is still unverified.
