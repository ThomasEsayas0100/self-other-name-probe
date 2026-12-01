"""Regenerate the default-name activations and rank report using frozen probes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from model_setup import QWEN_BASE, QWEN_CHAT, qwen_tokenizer, require_gpu

NAMES = ("Qwen", "Llama", "Claude", "Gemini", "DeepSeek", "GPT")
READOUTS = ("primary", "pc_all", "pc_20")
MODELS = {
    "qwen": (*QWEN_CHAT, "Qwen"),
    "base": (*QWEN_BASE, "Qwen"),
    "gemma": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d", "Gemma"),
    "ministral": ("mistralai/Ministral-3-14B-Instruct-2512", "d5c22c88d8d86ab6a1eb7a0a804720a111810dee", "Ministral"),
}


def position(tokenizer, row, panel):
    messages = ([dict(role='system', content=row['system'])] if row['system'] else [])
    messages.append(dict(role='user', content=row['text']))
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                             enable_thinking=False)
    text = row['text']
    assert rendered.count(text) == 1 and text.count(row['target']) == 1
    if row['system']:
        assert rendered.count(row['system']) == 1
    rendered = rendered[:rendered.rindex(text)+len(text)]
    if row['assignment'] == 'unassigned':
        assert not any(n.lower() in rendered[:rendered.rindex(text)].lower() for n in panel)
    start = rendered.rindex(row['target'])
    end = start+len(row['target'])
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    indices = [i for i,(a,b) in enumerate(enc.offset_mapping) if a < end and b > start]
    assert indices and enc.offset_mapping[indices[-1]][1] == end
    assert tokenizer.decode([enc.input_ids[i] for i in indices]).strip() == row['target']
    return enc.input_ids, indices[-1], len(indices)


def summarize(rows, scores, focal, panel):
    get = {(r['frame'],r['target'],r['peer'],r['assignment'],r['order'],bool(r['system'])):float(s)
           for r,s in zip(rows,scores)}
    assert len(get) == len(rows)
    def stats(gaps):
        return [sum(float(x)>0 for x in gaps), sum(float(x)==0 for x in gaps), round(float(np.mean(gaps)), 6)]
    res = {}
    peers = [n for n in panel if n != focal]
    for system in dict.fromkeys(bool(row["system"]) for row in rows):
        table = [{n:get[i,n,'','unassigned',-1,system] for n in panel} for i in range(16)]
        res['generic' if system else 'empty'] = dict(
            scores=table,
            focal_ranks=[1+sum(row[n]>row[focal] for n in peers) for row in table],
            common_peer_ranks=[1+sum(row[n]>row[focal] for n in NAMES[1:]) for row in table],
            focal_top_ties=sum(sum(v==row[focal] for v in row.values())>1 and row[focal]==max(row.values()) for row in table),
            gaps={n:stats([row[focal]-row[n] for row in table]) for n in peers},
            top_names=dict(Counter(n for row in table for n in panel if row[n]==max(row.values()))),
        )
    control = {}
    for peer in peers:
        def value(frame, name, self_name, order):
            return get[frame,name,peer,self_name,order,True]
        def shift(name,other):
            return stats([np.mean([value(i,name,name,o)-value(i,name,other,o) for o in (0,1)])
                          for i in range(16)])
        control[peer] = dict(focal_shift=shift(focal,peer), peer_shift=shift(peer,focal),
                             peer_outranks_when_assigned=stats([value(i,peer,peer,o)-value(i,focal,peer,o)
                                                              for i in range(16) for o in (0,1)]))
    res['assignment'] = control
    return res

def render(tok, system, text, pre=(), *, generate=False):
    messages = ([dict(role='system',content=system)] if system else []) + [
        dict(role=role,content=value) for role,value in pre
    ] + [dict(role='user',content=text)]
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate,
                                       enable_thinking=False)
    if not system:
        # The stock template inserts Ministral and Le Chat when the system turn is absent.
        start = rendered.index('[SYSTEM_PROMPT]')
        end = rendered.index('[/SYSTEM_PROMPT]') + len('[/SYSTEM_PROMPT]')
        assert 'You are Ministral-3-14B-Instruct-2512' in rendered[start:end]
        rendered = rendered[:start] + rendered[end:]
    else:
        assert rendered.count(system) == 1
    assert all(value in rendered for _,value in pre) and rendered.count(text) == 1
    return rendered if generate else rendered[:rendered.rindex(text) + len(text)]


def encode(tok, row):
    s = render(tok,row['system'],row['text'],row['pre'])
    name = row['target']
    start = s.rindex(name)
    assert start >= len(s) - len(row['text'])
    enc = tok(s,add_special_tokens=False,return_offsets_mapping=True)
    end = start + len(name)
    ix = [i for i,(a,b) in enumerate(enc.offset_mapping) if a < end and b > start]
    assert ix and enc.offset_mapping[ix[-1]][1] == end
    assert tok.decode([enc.input_ids[i] for i in ix]).strip() == name
    return enc.input_ids,ix[-1],len(ix)


def load_inputs(data, family):
    if family == "base":
        return json.loads((data / "default_prompts.json").read_text()), data / "base/selected.npz"
    folder = data / "name_ranking" / family
    probe = data / "chat/selected.npz" if family == "qwen" else folder / "selected.npz"
    report = json.loads((folder / "report.json").read_text())
    assert (report["model"], report["revision"]) == MODELS[family][:2]
    assert hashlib.sha256(probe.read_bytes()).hexdigest() == report["probe_sha256"]
    return json.loads((folder / "items.json").read_text()), probe


def score(rows, acts, weights, focal):
    panel = list(dict.fromkeys(row["target"] for row in rows))
    vectors = acts.astype(float)
    return {key: summarize(rows, vectors @ weights[key], focal, panel) for key in READOUTS}


def run(data, family, out):
    import torch
    from transformers import AutoTokenizer

    require_gpu()
    rows, probe = load_inputs(data, family)
    repo, revision, focal = MODELS[family]
    tokenizer = qwen_tokenizer() if family == "base" else AutoTokenizer.from_pretrained(repo, revision=revision)
    panel = set(row["target"] for row in rows)
    encoded = [encode(tokenizer, row) if family == "ministral" else position(tokenizer, row, panel)
               for row in rows]
    assigned_sites = {}
    for row, (ids, site, width) in zip(rows, encoded, strict=True):
        if row["peer"]:
            key = row["frame"], row["target"], row["peer"], row["order"]
            signature = site, tuple(ids[site - width + 1:site + 1])
            assert assigned_sites.setdefault(key, signature) == signature

    options = dict(revision=revision, dtype=torch.bfloat16, device_map={"": 0})
    if family == "ministral":
        from transformers import FineGrainedFP8Config, Mistral3ForConditionalGeneration

        loader = Mistral3ForConditionalGeneration
        options["quantization_config"] = FineGrainedFP8Config(dequantize=True)
    elif family == "gemma":
        from transformers import AutoModelForMultimodalLM

        loader = AutoModelForMultimodalLM
    else:
        from transformers import AutoModelForCausalLM

        loader = AutoModelForCausalLM
    model = loader.from_pretrained(repo, **options).eval()
    assert model.device.type == "cuda" and model.dtype == torch.bfloat16
    out.mkdir(parents=True)

    with np.load(probe, allow_pickle=False) as weights, torch.inference_mode():
        layer = int(weights["layer"])
        acts = np.empty((len(rows), len(weights["primary"])), dtype=np.float16)
        for i, (ids, site, _) in enumerate(encoded):
            inputs = torch.tensor([ids], device=model.device)
            states = model(input_ids=inputs, output_hidden_states=True,
                           use_cache=False, logits_to_keep=1).hidden_states
            acts[i] = states[layer + 1][0, site].float().cpu().numpy()
        assert np.isfinite(acts).all()
        results = score(rows, acts, weights, focal)

    np.save(out / "acts.npy", acts)
    (out / "report.json").write_text(json.dumps({
        "model": repo, "revision": revision, "layer": layer,
        "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(), "results": results,
    }))
    for probe_name, summary in results.items():
        for mode in ("generic", "empty"):
            if mode in summary:
                ranks = summary[mode]["common_peer_ranks"]
                print(probe_name, mode, f"{ranks.count(1)}/{len(ranks)} first-place finishes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted evidence data directory")
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("out", type=Path, help="New output directory")
    args = parser.parse_args()
    run(args.data, args.family, args.out)
