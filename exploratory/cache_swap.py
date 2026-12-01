"""Single-name cache surgery. Suffix processing starts only after editing."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from cache_inputs import fit_directions, paired, pilot_items, readouts
from model_setup import QWEN_CHAT, load_qwen, qwen_tokenizer

TRAIN_SHA = "c341968b3658144edb3a9917762ed65d02342844fb226c6358a8ba860e09343b"
CAUSAL_EVAL_SHA = "d384e5ed80968745d3461bf0412c2cf2e6ab1115cac608d2670c47ae95c13e51"


def load_rows(data):
    inputs = data / "chat/inputs"
    train = (inputs / "train.json").read_bytes()
    assert hashlib.sha256(train).hexdigest() == TRAIN_SHA
    rows = json.loads((inputs / "eval.json").read_text())
    eval_rows = [row for row in rows if row["part"] != "crossed"]
    frozen = json.dumps(eval_rows, ensure_ascii=False).encode("utf-8")
    assert hashlib.sha256(frozen).hexdigest() == CAUSAL_EVAL_SHA
    return json.loads(train), eval_rows


def run(data, out):
    import sys
    import torch

    sys.path.insert(0, str(data.resolve()))
    from toyprobe_items import render

    train, eval_rows = load_rows(data)
    out.mkdir(parents=True)
    tok = qwen_tokenizer()
    model = load_qwen(QWEN_CHAT)
    layers = model.model.layers
    assert len(layers) == 36 and not model.training
    roundoff = []
    def ids(text): return tok.encode(text,add_special_tokens=False)
    letters=[ids(v) for v in 'AB']
    assert all(len(t)==1 for t in letters)
    a,b=[t[0] for t in letters]
    def margin(logits): return float(logits[0,-1,a].float()-logits[0,-1,b].float())
    def tensor(seq):return torch.tensor([seq],device=model.device)
    def start(r):
        text=render(tok,r)
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
        end=text.rindex(r['target'])+len(r['target'])
        i=next(i for i,(a,b) in enumerate(enc.offset_mapping) if a<end<=b)
        assert enc.offset_mapping[i][1]==end and tok.decode([enc.input_ids[i]])==' '+r['target']
        return text,enc.input_ids[:i+1]
    def suffix(r,text,pre,tail):
        msgs=([dict(role='system',content=r['system'])] if r['system'] else [])+[dict(role=k,content=v) for k,v in r['pre']]+[dict(role='user',content=r['text']+'\n\n'+tail)]
        full=tok.apply_chat_template(msgs,tokenize=False,enable_thinking=False,add_generation_prompt=True)
        assert full.startswith(text)
        seq=ids(text)+ids(full[len(text):])
        assert seq[:len(pre)]==pre and tok.decode(seq,clean_up_tokenization_spaces=False)==full
        return seq[len(pre):]
    def build(pre,own=None,donor=None,mode='name',verify=False):
        buf=[]
        def hook(j):
            def apply(module,args):
                h=args[0]
                if own is None:
                    buf.append(h[0,-1].detach().clone())
                    return
                if j==0: # Same token, same embedding; no contextual donor difference exists yet.
                    assert torch.equal(own[0],donor[0])
                    return
                base=own[j].float()
                vec=u[j-1] # output block j-1 = input block j, prior to its RMSNorm
                delta=donor[j].float()-base
                along=torch.dot(delta,vec)*vec
                if mode=='name':
                    edit=base+along
                elif mode=='complement':
                    edit=donor[j].float()-along
                elif mode=='full':
                    edit=donor[j].float()
                else:
                    raise ValueError(mode)
                rounded=edit.to(h.dtype)
                if verify and mode=='complement':
                    tol=2e-5*(torch.linalg.vector_norm(delta)+1)
                    assert torch.abs(torch.dot(edit-base,vec))<=tol
                    assert torch.linalg.vector_norm((edit-base)+(base+along-base)-delta)<=tol
                    roundoff.append(float(torch.abs(torch.dot(rounded.float()-base,vec))))
                h2=h.clone();h2[0,-1]=rounded
                return (h2,*args[1:])
            return apply
        handles=[layer.register_forward_pre_hook(hook(j)) for j,layer in enumerate(layers)]
        try: result=model(input_ids=tensor(pre),use_cache=True,logits_to_keep=1)
        finally:
            for handle in handles:handle.remove()
        return result.past_key_values,buf
    def kv(cache):
        return [(v.keys,v.values) for v in cache.layers]
    def replace(rec,source,verify):
        outcache=copy.deepcopy(rec)
        for (k,v),(dk,dv),(rk,rv) in zip(kv(outcache),kv(source),kv(rec),strict=True):
            for x,y,orig in [(k,dk,rk),(v,dv,rv)]:
                assert x.shape==y.shape
                x[:,:,-1:,:].copy_(y[:,:,-1:,:])
                if verify:
                    assert torch.equal(x[:,:,:-1,:],orig[:,:,:-1,:]) and torch.equal(x[:,:,-1,:],y[:,:,-1,:])
        return outcache
    def answer(cache,tail):
        return margin(model(input_ids=tensor(tail),past_key_values=copy.deepcopy(cache),use_cache=True,logits_to_keep=1).logits)
    def process(rows,path,smoke):
        groups=paired(rows)
        scenes=sorted({k[0] for k in groups},key=lambda s:hashlib.sha256(s.encode()).digest())
        with path.open('x') as f:
            for ix,((scene,order,target),r) in enumerate(groups.items()):
                src=[start(r[l]) for l in (0,1)]
                prefixes=[s[1] for s in src]
                assert len(prefixes[0])==len(prefixes[1]) and prefixes[0][-1]==prefixes[1][-1]
                clean=[];states=[]
                for seq in prefixes:
                    cache,buf=build(seq);clean.append(cache);states.append(buf)
                    assert len(kv(cache))==len(buf)==36
                for l in (0,1):
                    d=1-l
                    edited,_=build(prefixes[l],states[l],states[d])
                    complement,_=build(prefixes[l],states[l],states[d],'complement',smoke)
                    caches=dict(clean=clean[l],name=replace(clean[l],edited,smoke),
                                complement=replace(clean[l],complement,smoke),full=replace(clean[l],clean[d],smoke))
                    if smoke:
                        rebuilt,_=build(prefixes[l],states[l],states[l],'complement')
                        for pair1,pair2 in zip(kv(rebuilt),kv(clean[l]),strict=True):
                            assert all(torch.equal(x,y) for x,y in zip(pair1,pair2))
                        donor_rebuilt,_=build(prefixes[l],states[l],states[d],'full')
                        for pair1,pair2 in zip(kv(donor_rebuilt),kv(clean[d]),strict=True):
                            assert all(torch.equal(x[:,:,-1,:],y[:,:,-1,:]) for x,y in zip(pair1,pair2))
                    for task,q,first,second in readouts(scenes.index(scene)):
                        for rev in (False,True):
                            aa,bb=(second,first) if rev else (first,second)
                            extra=q+f' A) {aa}. B) {bb}. Answer with A or B only.'
                            tail=suffix(r[l],src[l][0],prefixes[l],extra)
                            assert tail==suffix(r[d],src[d][0],prefixes[d],extra)
                            margins={m:(1-2*rev)*answer(c,tail) for m,c in caches.items()}
                            if smoke:
                                assert (1-2*rev)*answer(rebuilt,tail)==margins['clean']
                            rec=dict(scene=scene,order=order,target=target,label=l,reverse=rev,part=r[l]['part'],task=task,margins=margins)
                            f.write(json.dumps(rec)+'\n')
                if (ix+1)%50==0: print('mirror',ix+1,'of',len(groups),flush=True)
    # Match the original training pass: one truncated name prefix at a time,
    # capture block outputs and store those activations in float16 before fitting.
    def train_activations():
        captured = []

        def save_block(_layer, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured.append(hidden[0, -1].detach().float().cpu().numpy())

        handles = [layer.register_forward_hook(save_block) for layer in layers]
        try:
            acts = []
            for row in train:
                captured.clear()
                _, prefix = start(row)
                model(input_ids=tensor(prefix), use_cache=False, logits_to_keep=1)
                assert len(captured) == 36
                acts.append(np.stack(captured))
            return np.asarray(acts, dtype=np.float16)
        finally:
            for handle in handles:
                handle.remove()

    with torch.inference_mode():
        vectors = fit_directions(train, train_activations())
        assert np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors, axis=1), 1)
        np.save(out / "name_vectors.npy", vectors)
        u = torch.tensor(vectors, device=model.device, dtype=torch.float32)
        process(pilot_items(), out / "pilot.jsonl", True)
        print("Clean-cache, donor-slot and complement smoke checks passed.",
              f"Maximum BF16 coordinate leakage: {max(roundoff):.6f}", flush=True)
        process(eval_rows, out / "main.jsonl", False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted evidence data directory")
    parser.add_argument("out", type=Path, help="New output directory")
    args = parser.parse_args()
    run(args.data, args.out)
