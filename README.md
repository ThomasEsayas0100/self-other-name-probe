# Probing self–other name references in Qwen

When a chat mentions “Brennan,” can we tell from Qwen3-8B’s internal state whether the name refers to the assistant answering? A score learned from ordinary name assignments correctly ordered **93 of 94 mirrored comparisons** when both the way identity was established and the way the name appeared were held out.

## What changes between two chats?

Imagine these two conversations. The final question is identical.

| | Chat A | Chat B |
| --- | --- | --- |
| Assignment | You are Brennan. Nolan is another assistant. | You are Nolan. Brennan is another assistant. |
| User question | Did **Brennan** suggest the Friday session? | Did **Brennan** suggest the Friday session? |

We record the hidden state as Qwen reads “Brennan” in each question. The name refers to the answering assistant in A and the other assistant in B. A **linear probe** gives each state a score by projecting it onto a learned direction. The comparison succeeds if A scores higher than B. Holding the name fixed means a constant preference for “Brennan” cancels out.

## What had to generalize?

The probes trained on direct questions and five ways of establishing the assistant’s identity. We selected the block using only training routes. The joint holdout changed two things at once. Qwen had to use the current channel and a directory to work out its assigned name, and the user mentioned the target name inside quoted text. Across 47 such scenes, the difference-of-means direction and full logistic regression each got 93 of 94 comparisons right. Logistic regression restricted to 20 principal components got 92 of 94.

## Exploratory follow-ups

- **Can the score pick the assistant’s name in one chat?** On the joint holdout, the mean direction ranked the assistant’s name above the other name only 57.4% of the time. A name’s score can rise reliably when its assignment changes even if another name starts with a higher score.
- **Does changing the representation move the answer?** We copied information from the mirrored chat into the target name’s cache at every layer. Copying only the component along each layer’s learned direction shifted the model’s answer toward the donor attribution by 13.64 percentage points on average. Copying the remaining components shifted it by 10.47 points, and copying the whole entry shifted it by 24.84 points. The ordering varied by condition.
- **What happens without an assigned name?** The notebook compares scores for supplied model names across families and checks how often Qwen’s base and instruction-tuned checkpoints generate “Qwen” when asked their identity.

## Run in Colab

1. [Open the notebook in Colab](https://colab.research.google.com/github/ThomasEsayas0100/self-other-name-probe/blob/main/qwen_identity_walkthrough.ipynb).
2. Choose a CPU runtime and select **Run all**. Setup downloads the 213 MiB evidence ZIP and reuses the extracted data for the rest of the session.

If the automatic download fails, upload the [evidence ZIP](https://github.com/ThomasEsayas0100/self-other-name-probe/releases/tag/v0.1.0) to Colab and rerun the setup cell. The last notebook section offers an optional live GPU example.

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
