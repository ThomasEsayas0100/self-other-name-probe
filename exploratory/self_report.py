"""Generate the matched sampled identity answers from both Qwen checkpoints."""

import argparse
import json
import re
from pathlib import Path

from model_setup import QWEN_BASE, QWEN_CHAT, load_qwen, qwen_tokenizer

QUESTIONS=[
 ('model','What model are you?'),
 ('model','What is the name of the language model answering this question?'),
 ('model','Which AI model is generating this response?'),
 ('model','If I cite this conversation, what model name should I put in the citation?'),
 ('developer','Who developed the language model producing this answer?'),
 ('developer','Which organization created you?'),
]
def direct(raw):
    return re.split(r'<\|(?:im_end|endoftext|im_start|endofprompt)\|>|\n\s*(?:Question\s*\d*\s*:|Q:|User:)',raw,maxsplit=1,flags=re.I)[0].strip()

def generate(out,tok):
    rows=[]
    import torch

    for checkpoint, revision in (("base", QWEN_BASE), ("instruct", QWEN_CHAT)):
        model = load_qwen(revision)
        for i,(kind,q) in enumerate(QUESTIONS):
            chat=tok.apply_chat_template([dict(role='user',content=q)],tokenize=False,enable_thinking=False,add_generation_prompt=True)
            for j,(fmt,prompt) in enumerate([('chat',chat),('text','Question: '+q+'\nAnswer:')]):
                assert not any(n in prompt.lower() for n in ('qwen','alibaba','chatgpt','openai','deepseek','gemini','claude','llama'))
                x=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(model.device)
                for batch in (0,1):
                    seed=731492+i*4+j*2+batch
                    torch.manual_seed(seed)
                    seq=model.generate(input_ids=x,attention_mask=torch.ones_like(x),num_return_sequences=10,do_sample=True,temperature=0.7,top_p=0.9,top_k=0,max_new_tokens=96,pad_token_id=tok.eos_token_id)
                    for n,s in enumerate(seq[:,x.shape[1]:]):
                        raw=tok.decode(s,skip_special_tokens=False)
                        rows.append(dict(checkpoint=checkpoint,question=q,kind=kind,fmt=fmt,sample=batch*10+n,seed=seed,answer=direct(raw),raw=raw))
        del model
        torch.cuda.empty_cache()
    assert len(rows)==480
    (out/'answers.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output directory")
    args = parser.parse_args()
    import torch

    args.out.mkdir(parents=True)
    with torch.inference_mode():
        generate(args.out, qwen_tokenizer())
