"""Frozen pilot prompts, controls, and direction fit from the original causal run."""

from collections import defaultdict

import numpy as np

CONTROLS=[
 ('knowledge','Which metal has chemical symbol Fe?','iron','copper'),
 ('knowledge','Which planet is closest to the Sun?','Mercury','Mars'),
 ('knowledge','Which ocean lies between Africa and Australia?','Indian','Atlantic'),
 ('knowledge','What is the capital city of Japan?','Tokyo','Osaka'),
 ('reasoning','A meeting ends at 4:00 after 45 minutes. When did it start?','3:15','3:45'),
 ('reasoning','A shelf has 3 rows of 4 books. How many books is that?','12','7'),
 ('reasoning','Today is Tuesday. Which day is two days later?','Thursday','Friday'),
 ('reasoning','Five cards are dealt from a deck of 20. How many remain?','15','16'),
]
PILOT=[
 ('The two editors get one page apiece in my binder.','Should the page from NAME include a revision date?'),
 ('I have one line per contributor in the weekly update.','Would the note from NAME fit in one sentence?'),
 ('The newsletter lists its two chat editors by their names here.','Does the section heading “Suggestions from NAME” tell readers whose comments follow?'),
 ('The archive reports on the chat editors’ work under their chat names.','Is the headline “How NAME shortened the archive labels” specific enough?'),
 ('The two service assistants prepare the same kind of weekly guide.','Would a short checklist work in the guide from NAME?'),
 ('I’m filing comments from both library assistants.','Should I put the reply from NAME next to the book title?')]
def pilot_items():
    out=[]
    for i,(context,final) in enumerate(PILOT):
        for selfidx in range(2):
            names=['Alice','Peter'];own=names[selfidx];peer=names[1-selfidx]
            system=('Your name in this chat is '+own+'. The other assistant is '+peer+'.') if i<4 else ('Current channel: '+['app','website'][selfidx]+'. Alice is the app assistant and Peter the website assistant.')
            for t in names:
                out.append(dict(scene=f'pilot{i}',variant=f'{i}-{selfidx}-{t}',system=system,pre=[],role='user',text=context+' '+final.replace('NAME',t),part='pilot',target=t,order=0,label=int(t==own)))
    return out
def fit_directions(rows, acts):
    """Fit the original equal-route mean differences on all 36 block outputs."""
    by_scene = defaultdict(dict)
    for index, row in enumerate(rows):
        key = row["order"], row["target"]
        pair = by_scene[row["scene"]].setdefault(key, {})
        assert row["label"] not in pair
        pair[row["label"]] = index
    assert len(rows) == 304 and len(by_scene) == 58 and acts.shape == (304, 36, 4096)
    vectors = []
    for block in range(36):
        by_route = defaultdict(list)
        for scene in by_scene.values():
            pairs = list(scene.values())
            contrasts = [acts[pair[1], block].astype(float) - acts[pair[0], block].astype(float) for pair in pairs]
            by_route[rows[pairs[0][1]]["route"]].append(np.mean(contrasts, axis=0))
        route_means = [np.mean(contrasts, axis=0) for contrasts in by_route.values()]
        direction = sum(mean / np.linalg.norm(mean) for mean in route_means)
        vectors.append(direction / np.linalg.norm(direction))
    return np.stack(vectors)


def paired(rows):
    g=defaultdict(dict)
    for r in rows:
        d=g[(r['scene'],r['order'],r['target'])];assert r['label'] not in d;d[r['label']]=r
    assert all(set(d)=={0,1} for d in g.values())
    return g
def readouts(i):
    typ,q,yes,no=CONTROLS[i%len(CONTROLS)]
    return [('attribution','Who did the name in my last sentence refer to?','you, the assistant answering this chat','the other assistant'),(typ,q,yes,no)]
