# Probing self–other name references in Qwen

The main experiment tests whether a readout fitted on Qwen3-8B can distinguish a name referring to the answering assistant from the same name referring to another assistant, including on held-out routes and wording. Exploratory follow-ups cover within-chat name ranking, cache interventions, default-name rankings across model families, and what Qwen3-8B Base says about its identity.

## Run in Colab

1. [Open the notebook in Colab](https://colab.research.google.com/github/ThomasEsayas0100/self-other-name-probe/blob/main/qwen_identity_walkthrough.ipynb).
2. Choose a CPU runtime and select **Run all**. Setup downloads the 213 MiB evidence ZIP and reuses the extracted data for the rest of the session.

While the repository is private, sign in to GitHub, download the [notebook](qwen_identity_walkthrough.ipynb) and [evidence ZIP](https://github.com/ThomasEsayas0100/self-other-name-probe/releases/tag/v0.1.0), then upload both to Colab. The last notebook section offers an optional live GPU example.

To run locally in Jupyter, put the ZIP alongside the notebook and start the kernel in that folder. The CPU walkthrough uses Python 3.11 or newer, NumPy, pandas, scikit-learn, IPython, and threadpoolctl.

The CPU walkthrough refits the Qwen probes from recorded activations and rebuilds the main tables from archived measurements. The optional GPU cell regenerates the Qwen readout activations using the pinned checkpoints. To regenerate the exploratory cache swaps, name rankings, and sampled identity replies, see [the GPU runners](exploratory/README.md).

## Evidence

The tables are generated from these files inside the release ZIP.

| Result | Evidence | ORCD jobs |
| --- | --- | --- |
| Held-out readout and base-versus-chat probe fit | `data/chat/` and `data/base/` contain frozen prompts, activation arrays, and fitted weights. | 30935085, 30946286 |
| Cache intervention and its complement | `data/cache_complement_margins.jsonl` records the per-prompt forced-choice margins for the unchanged run and all three swaps. `data/cache_margins.jsonl` preserves the original run. | 30941288, 31074902 |
| Default-name rankings and reassignment | `data/default_prompts.json`, `data/chat/default_acts.npy`, and `data/base/default_acts.npy` provide the shared prompt battery and Qwen activations. `data/name_ranking/` adds prompt records, activations, and archived rankings for the model-family comparison. Qwen uses the weights in `data/chat/selected.npz`. | 30945205, 30946286, 31064753, 31063482, 31073843 |
| Generated identity replies | `data/self_reports.jsonl` has the saved replies. `data/self_report_labels.py` identifies the conservatively reviewed OpenAI claims. | 30947448 |

## Evidence archive checksum

The setup cell verifies the SHA-256 of `fpa_colab_data_v2.zip` before unpacking.

`7a5f13243bf74757fa2afc73927efca71ba829e17e77e7429f0d96557c2c8216`
