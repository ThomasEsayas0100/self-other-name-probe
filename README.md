# Probing self–other name references in Qwen

## Problem

For LMs to be as conversational as they are, they need to have the basic ability of entity binding, that is, understanding what names refer to what entities in the conversation. As a result, an LM addressed by its assigned name should recognize the name as referring to *itself*. We take itself to be loosely defined as the assistant role answering within the conversation. Since LMs can seemingly distinguish self-referring names from other-referring names within a conversation, we ask: can a simple linear readout of an LM’s internal state track this self-other distinction? Specifically, we focused on Qwen3-8B as a small exploration of this question, and sought to find such a direction via a difference-of-means and several logistic regression linear probes.

![Mirrored prompts. The user message mentions “Alden” in both inputs. Only the assignment of the two names changes.](assets/matched-pair.png)

*Mirrored prompts change the identity assignments while holding the user message fixed.*

## Approach

To develop either probe, we would need representations comparing self and other. We design mirrored prompts for which, at the same *target name* token read, one prompt refers to the current assistant and the other to a different assistant — the queried name and final message are held fixed while the assignment changes. Our design varies prompts by *identity routes*, the manner in which the assistant’s name is established, and *reference types*, the manner in which the target name is brought up. To demonstrate generalization, we held out both identity routes and a reference type to see if a direction trained on five routes and one reference type generalizes to novel ones.

With the two representations now defined, we can calculate a difference of means probe and logistic regression probes evaluating on $w^\top (h_i^\text{self} - h_i^\text{other}) > 0$ (details in notebook). We chose to read-out from only one block, selected by leave-one-route-out validation in the training set.

## Results

We scored by comparing the two hidden states at the target name. Looking back at the figure, when Qwen reads “Alden” in the user message, does the probe give it a higher score in Input A, where “Alden” refers to the answering assistant? Each mirrored comparison gives us one chance to get that ordering right.

What happens when we change both how Qwen learns its name and how the user brings it up? During training, the user mentioned the name in a direct question. In the joint holdout, the name appeared inside a quotation. Qwen also had to work out its name by looking up which assistant was assigned to the current channel. Both changes were held out when we fit the probes and selected the block.

Across 47 such scenes, the difference-of-means probe and the full logistic regression probe each ranked Self above Other on **93 of 94 mirrored comparisons**. When we restricted logistic regression to 20 principal components, it still got **92 of 94** right. Even the simple direction obtained by averaging the Self–Other differences carried over to these new conversations.

### Exploratory · Can we pick the assistant’s name within one chat?

The mirrored comparison holds the name fixed. That helps control for a shortcut. If the probe generally gives “Alden” a high score, that preference applies to both sides of the comparison. But what if we only have one chat and want to know which of its two names refers to the assistant?

Suppose the score for “Alden” rises from 2 to 3 when it becomes the assistant’s name, and the score for “Vera” rises from 7 to 8 under the same change. The probe gets both mirrored comparisons right. Yet in the chat where the assistant is called “Alden,” its score of 3 still falls below the 7 for “Vera.” On the same joint holdout, the mean-difference probe picked the assistant’s name within a chat only **57.4%** of the time. The change in a given name’s score tracked its assignment much more reliably than the raw scores ranked different names.

### Exploratory · Does changing the representation change the answer?

So far we have read a difference in Qwen’s hidden state. Does that difference influence whom Qwen credits when it answers? We took two mirrored prompts, used one as the donor, and changed what later tokens in the receiving chat could read from the target name’s cache entry. The earlier assignment in the receiving chat stayed in place. We measured how far the edit moved the probability of the attribution that would be correct in the donor chat and wrong in the receiving chat.

We fit a separate direction at each layer and made each kind of edit at every layer. The shifts below are averages relative to the unedited receiver.

| What we copied from the donor at the target name | Shift toward the donor’s attribution |
| --- | ---: |
| Only the hidden-state component along the learned direction | +13.64 percentage points |
| Only the components orthogonal to the learned direction | +10.47 percentage points |
| The full name-token cache entry | +24.84 percentage points |

How much of the full swap could we reproduce with the learned direction alone? Dividing 13.64 by 24.84 gives **55%**. We can also ask how much of the shift we lost when we left the direction out. The shift fell from 24.84 to 10.47 points, a **58%** reduction. On average, copying the one learned coordinate per layer moved attribution more than copying the remaining 4,095 dimensions together. That ordering varied across prompts. For quoted names, the remaining dimensions produced the larger shift.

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
