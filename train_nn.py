#!/usr/bin/env python3
"""Train the tiny headline -> slots neural network for the ASCII animator.

Features (identical in index.html): words + char 3-5 grams + word bigrams,
FNV-1a hashed into 1024 dims, L2-normalized.
Model: 1024 -> 48 (ReLU) -> actor(8) + setting(8) + action(8) + urgency(1).
Trained with NumPy (Adam), int8-quantized, embedded into index.html between
the NN_WEIGHTS markers (and written to nn-weights.json for inspection).

Run: py -3.14 train_nn.py
"""
import base64
import json
import random
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DIM, HID, OUT = 1024, 48, 25
ACTORS = ['person', 'animal', 'air', 'land', 'sea', 'robot', 'group', 'object']
SETTINGS = ['city', 'coast', 'forest', 'snow', 'stage', 'space', 'night', 'indoor']
ACTIONS = ['idle', 'celebrate', 'wave', 'travel', 'rise', 'fall', 'shake', 'meet']

# ---------------- feature extraction (mirror of nnFeatures in index.html) ----------------
def hash_str(s: str) -> int:
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h % DIM

def features(text: str) -> np.ndarray:
    words = re.sub(r'[^a-z0-9\s]', ' ', text.lower()).split()
    x = np.zeros(DIM, dtype=np.float64)
    def add(f):
        x[hash_str(f)] += 1.0
    for w in words:
        add('w:' + w)
        pw = '#' + w + '#'
        for n in (3, 4, 5):
            for i in range(len(pw) - n + 1):
                add('c%d:%s' % (n, pw[i:i + n]))
    for i in range(len(words) - 1):
        add('b:%s_%s' % (words[i], words[i + 1]))
    norm = np.linalg.norm(x)
    if norm > 0:
        x /= norm
    return x

# ---------------- word banks (deliberately broader than the JS rule lists) ----------------
ACTOR_BANKS = {
    'person': ['singer', 'actor', 'actress', 'teacher', 'doctor', 'farmer', 'student', 'mother', 'father',
               'minister', 'mayor', 'writer', 'artist', 'chef', 'pilot', 'nurse', 'poet', 'lawyer', 'judge',
               'priest', 'soldier', 'athlete', 'comedian', 'presenter', 'influencer', 'model', 'builder',
               'driver', 'tourist', 'visitor', 'celebrity', 'musician', 'superstar', 'violinist', 'pianist',
               'goalkeeper', 'marathon runner', 'firefighter', 'lifeguard', 'astronaut trainee', 'beekeeper'],
    'animal': ['cat', 'dog', 'bird', 'horse', 'fish', 'shark', 'whale', 'bear', 'fox', 'deer', 'elephant',
               'lion', 'tiger', 'monkey', 'pig', 'cow', 'sheep', 'goat', 'chicken', 'duck', 'owl', 'eagle',
               'penguin', 'panda', 'koala', 'kangaroo', 'wolf', 'snake', 'frog', 'turtle', 'bee', 'butterfly',
               'dolphin', 'octopus', 'mouse', 'rabbit', 'kitten', 'puppy', 'seagull', 'hedgehog'],
    'air': ['plane', 'airline', 'aircraft', 'jet', 'flight', 'helicopter', 'airliner', 'seaplane', 'glider', 'blimp'],
    'land': ['car', 'train', 'bus', 'truck', 'bike', 'motorbike', 'taxi', 'van', 'tram', 'scooter', 'lorry', 'ambulance'],
    'sea': ['ship', 'boat', 'ferry', 'yacht', 'tanker', 'submarine', 'vessel', 'barge', 'canoe', 'sailboat', 'cargo ship'],
    'robot': ['robot', 'android', 'automaton', 'cyborg', 'mechanoid', 'service robot', 'humanoid'],
    'group': ['team', 'group', 'students', 'protesters', 'crowd', 'workers', 'farmers', 'supporters', 'fans',
              'choir', 'orchestra', 'villagers', 'audience', 'crew', 'performers', 'dancers'],
    'object': ['statue', 'painting', 'telescope', 'microscope', 'artefact', 'sculpture', 'relic', 'exhibit', 'jewel', 'comet'],
}
SETTING_BANKS = {
    'city': ['the city centre', 'downtown', 'the capital', 'a busy street', 'the town square', 'the high street', 'a crowded market square', 'the city'],
    'coast': ['the coast', 'the beach', 'an island', 'the open sea', 'the shoreline', 'a coastal town', 'the seaside', 'a river port'],
    'forest': ['the rainforest', 'a forest', 'the jungle', 'the woods', 'a national park', 'the Amazon', 'deep in the countryside', 'a nature reserve'],
    'snow': ['the Arctic', 'a snowy village', 'the frozen north', 'an ice field', 'the winter mountains', 'a blizzard-hit town'],
    'stage': ['the red carpet', 'a film premiere', 'a concert stage', 'an awards ceremony', 'a Hollywood premiere', 'a music festival', 'the Grammys', 'the Oscars', 'a theatre stage'],
    'space': ['outer space', 'low orbit', 'the Moon', 'Mars', 'a space station', 'deep space', 'Earth orbit'],
    'night': ['at night', 'under the stars', 'after dark', 'in the dead of night', 'on a dark road', 'at midnight'],
    'indoor': ['a hospital', 'a school', 'an office', 'a museum', 'a library', 'a restaurant', 'a prison', 'a courtroom', 'a laboratory', 'a classroom'],
}
ACTION_BANKS = {
    'idle': ['appears', 'is pictured', 'is seen', 'poses', 'stands', 'waits', 'looks on', 'is spotted'],
    'celebrate': ['wins', 'won', 'celebrates victory', 'claims the title', 'triumphs', 'lifts the trophy', 'secures gold', 'is crowned champion'],
    'wave': ['waves to fans', 'greets', 'arrives to applause', 'returns to cheers', 'welcomes', 'waves from the stage'],
    'travel': ['travels', 'flies', 'journeys', 'sails', 'drives', 'sets off', 'returns', 'crosses', 'tours'],
    'rise': ['launches', 'rises', 'climbs', 'soars', 'emerges', 'lifts off', 'is unveiled', 'ascends'],
    'fall': ['falls', 'fell', 'drops', 'collapses', 'crashes', 'plunges', 'tumbles', 'sinks'],
    'shake': ['shakes', 'trembles', 'shudders', 'jolts', 'rattles', 'sways violently'],
    'meet': ['meets', 'holds talks with', 'visits', 'hosts', 'sits down with', 'negotiates with', 'greets officials'],
}
STEP_FILLERS = ['under tight security', 'amid cheers', 'in emotional scenes', 'after weeks of planning', 'in front of crowds',
                'during the annual event', 'in a rare appearance', 'as cameras flash', 'in the rain', 'before a stunned crowd']
FILLERS = ['officials say', 'reports say', 'in a statement', 'after a long wait', 'for the first time', 'this morning',
           'onlookers say', 'in a surprise move', 'ahead of schedule', 'under the spotlight', 'in new pictures',
           'according to witnesses', 'say organisers', 'in the latest update', 'experts say', 'after years of work']
URGENCY_TAILS = ['as toll rises', 'amid emergency response', 'in fatal incident', 'as crisis deepens', 'after deadly attack', 'as victims are named']
ADJECTIVES = ['young', 'veteran', 'local', 'national', 'rising', 'beloved', 'award-winning', 'world-famous', None, None, None]

# Hand-labelled seed headlines: (headline, actor, setting, action, urgency)
SEEDS = [
    ("US official disputes China's account of Trump's Taiwan remarks", 'person', 'city', 'meet', 0),
    ("US lawmakers pass chip export limits aimed at China", 'group', 'city', 'idle', 0),
    ("China calls the US chip restrictions egregious", 'person', 'city', 'shake', 0),
    ("Trump and Eisenkot meet: no immediate plan to attack Iran", 'person', 'city', 'meet', 1),
    ("UN Security Council backs a caretaker Secretary-General", 'group', 'city', 'meet', 0),
    ("EU says it is sending nearly 10 billion to Ukraine", 'person', 'city', 'travel', 0),
    ("Russia hopes for new talks with US and Ukraine", 'group', 'city', 'meet', 0),
    ("Iran says a tanker hit a mine in the Strait of Hormuz", 'sea', 'coast', 'fall', 1),
    ("Kuwait intercepts a missile attack", 'air', 'city', 'fall', 1),
    ("Sudan: over 19 million face severe food insecurity", 'group', 'city', 'shake', 1),
    ("US approves possible military sale to Saudi Arabia", 'person', 'city', 'idle', 0),
    ("North Korea threatens Japan over military build-up", 'person', 'city', 'shake', 1),
    ("Sheikh Hasina announces possible return to Bangladesh", 'person', 'city', 'travel', 0),
    ("Peru landslide kills at least 23", 'group', 'forest', 'fall', 1),
    ("35 miners trapped in flooded Bolivian gold mine", 'group', 'indoor', 'shake', 1),
    ("Thailand charges man with recruiting fighters for Russia", 'person', 'indoor', 'idle', 0),
    ("Buffalo supermarket shooter convicted on federal charges", 'person', 'indoor', 'idle', 1),
    ("SpaceX Starship caught by tower after 16th test flight", 'air', 'space', 'rise', 0),
    ("Kenya expected to finish Ebola monitoring period", 'person', 'indoor', 'idle', 0),
    ("Xbox outage hits players before Christmas", 'person', 'indoor', 'fall', 0),
    ("Trump confirms deal to sell historic property near White House", 'person', 'city', 'idle', 0),
    ("No immediate plan for further military action in Iran, says Trump", 'person', 'city', 'shake', 1),
    ("Russian strikes kill at least 10 in Ukraine on eve of Christmas ceasefire", 'group', 'city', 'shake', 1),
    ("Serbia's student movement finally agrees PM choice two months after Vucic ousted", 'group', 'city', 'meet', 0),
    ("An uncontacted tribe has emerged from the Amazon in Brazil", 'group', 'forest', 'rise', 0),
    ("India-Bangladesh tensions simmer as Hasina signals bid to return", 'person', 'city', 'travel', 0),
    ("UK renews calls for release of Jimmy Lai following reports of hospitalisation", 'person', 'indoor', 'idle', 0),
    ("SpaceX makes historic double catch of Starship rocket", 'air', 'space', 'rise', 0),
    ("Somalia's national airline is back, but for how long can it stay airborne?", 'air', 'city', 'travel', 0),
    ("Serbia blast death toll rises to 20 as Russia continues to deny involvement", 'group', 'city', 'shake', 1),
    ("'Dunesday' lifts Hollywood box office past $10bn for first time since pandemic", 'person', 'stage', 'celebrate', 0),
    ("New Israeli PM Eisenkot meets Trump for first time, with Iran high on agenda", 'person', 'city', 'meet', 0),
    ("Spain's Supreme Court upholds Luis Rubiales conviction over World Cup kiss", 'person', 'indoor', 'idle', 0),
    ("What we know about Ukraine's new ballistic missile", 'air', 'space', 'rise', 1),
    ("Houthis and Yemen government trade blame after strike kills 17", 'group', 'city', 'shake', 1),
    ("Iran blames US for deadly drone strike in Iraq", 'air', 'city', 'fall', 1),
    ("India bans foreigners from joining anti-government protests", 'group', 'city', 'shake', 1),
    ("Johannesburg mayor cuts services to Nigerian diplomatic mission over unpaid bill", 'person', 'indoor', 'idle', 0),
    ("Singapore jails man who punched passenger for reclining seat on flight", 'person', 'indoor', 'shake', 1),
    ("US Federal Trade Commission sues Roblox and its CEO over child safety claims", 'person', 'indoor', 'idle', 0),
    ("Singer announces world tour dates", 'person', 'stage', 'wave', 0),
    ("Actor wins Oscar for acclaimed film role", 'person', 'stage', 'celebrate', 0),
    ("Hollywood star arrives at premiere to cheering fans", 'person', 'stage', 'wave', 0),
    ("Pop star releases new album to critical acclaim", 'person', 'stage', 'rise', 0),
    ("Band plays surprise gig at music festival", 'group', 'stage', 'celebrate', 0),
    ("Comedian announces nationwide stand-up tour", 'person', 'stage', 'travel', 0),
    ("Award-winning actress honoured at ceremony", 'person', 'stage', 'celebrate', 0),
    ("Cat rescued from tree by firefighters", 'animal', 'forest', 'rise', 0),
    ("Dog wins national obedience championship", 'animal', 'city', 'celebrate', 0),
    ("Eagle soars over coastal cliffs", 'animal', 'coast', 'rise', 0),
    ("Penguin released back into the wild", 'animal', 'coast', 'travel', 0),
    ("Elephant escapes zoo enclosure at night", 'animal', 'night', 'travel', 0),
    ("Whale strands on beach as volunteers rush to help", 'animal', 'coast', 'shake', 1),
    ("New airline launches direct flights to island", 'air', 'coast', 'travel', 0),
    ("Plane makes emergency landing in snowstorm", 'air', 'snow', 'fall', 1),
    ("Ferry sinks in rough seas near island", 'sea', 'coast', 'fall', 1),
    ("Ship carries aid supplies to coastal village", 'sea', 'coast', 'travel', 0),
    ("Train derails in forest valley", 'land', 'forest', 'fall', 1),
    ("Bus drives through flooded city streets", 'land', 'city', 'travel', 0),
    ("Robot assistant unveiled at technology show", 'robot', 'indoor', 'rise', 0),
    ("Students protest over exam changes in capital", 'group', 'city', 'shake', 0),
    ("Farmers march through town in protest", 'group', 'city', 'travel', 0),
    ("Scientists discover ancient statue deep in jungle", 'person', 'forest', 'rise', 0),
    ("Rare painting goes on display at museum", 'object', 'indoor', 'idle', 0),
    ("Telescope reveals distant planet", 'object', 'space', 'rise', 0),
    ("Ancient temple emerges from forest canopy", 'object', 'forest', 'rise', 0),
    ("Volunteers plant trees in snowy mountain village", 'group', 'snow', 'idle', 0),
    ("Meteor showers light up night sky over desert", 'object', 'night', 'rise', 0),
    ("Hospital opens new maternity unit", 'person', 'indoor', 'rise', 0),
    ("School choir performs for parents", 'group', 'indoor', 'celebrate', 0),
    ("Chef wins national cooking championship", 'person', 'indoor', 'celebrate', 0),
    ("Couple marries in beach ceremony at sunset", 'person', 'coast', 'celebrate', 0),
]

def cap1(s: str) -> str:
    return s[0].upper() + s[1:] if s else s

def synthetic(rng: random.Random, n: int):
    out = []
    templates = [
        "{A} {V} {S}",
        "{A} {V} {S} {step}",
        "{A} {V} {S}, {F}",
        "{Fcap}: {A} {V} {S}",
        "{A} {V} {S} as {U}",
        "{Acap} {V} {S} {step}",
    ]
    for _ in range(n):
        actor = rng.choice(ACTORS)
        setting = rng.choice(SETTINGS)
        action = rng.choice(ACTIONS)
        urgency = 1 if rng.random() < 0.18 else 0
        adj = rng.choice(ADJECTIVES)
        noun = rng.choice(ACTOR_BANKS[actor])
        det = rng.choice(['', 'The ', 'A '])
        a_phrase = det + ((adj + ' ') if adj else '') + noun
        headline = rng.choice(templates).format(
            A=a_phrase, Acap=cap1(a_phrase),
            V=rng.choice(ACTION_BANKS[action]),
            S=rng.choice(SETTING_BANKS[setting]),
            step=rng.choice(STEP_FILLERS),
            F=rng.choice(FILLERS), Fcap=cap1(rng.choice(FILLERS)),
            U=rng.choice(URGENCY_TAILS),
        )
        out.append((cap1(headline) if not headline[0].isupper() else headline, actor, setting, action, urgency))
    return out

def build_dataset():
    rng = random.Random(1234)
    data = list(SEEDS) * 5 + synthetic(rng, 7000)
    rng.shuffle(data)
    return data

# ---------------- model (shared hidden layer, 4 heads) ----------------
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def forward(X, W1, b1, W2, b2):
    H = np.maximum(0, X @ W1 + b1)
    logits = H @ W2 + b2
    pa = softmax(logits[:, 0:8]); ps = softmax(logits[:, 8:16]); pc = softmax(logits[:, 16:24])
    pu = 1 / (1 + np.exp(-logits[:, 24:25]))
    return H, pa, ps, pc, pu

def evaluate(X, labels, W1, b1, W2, b2):
    _, pa, ps, pc, pu = forward(X, W1, b1, W2, b2)
    ya, ys, yc, yu = labels
    acc = lambda P, y: float((P.argmax(axis=1) == y).mean())
    return {
        'actor': acc(pa, ya), 'setting': acc(ps, ys), 'action': acc(pc, yc),
        'urgency': float(((pu[:, 0] >= 0.5).astype(int) == yu).mean()),
    }

def main():
    data = build_dataset()
    texts = [d[0] for d in data]
    ya = np.array([ACTORS.index(d[1]) for d in data])
    ys = np.array([SETTINGS.index(d[2]) for d in data])
    yc = np.array([ACTIONS.index(d[3]) for d in data])
    yu = np.array([d[4] for d in data], dtype=np.float64)
    X = np.stack([features(t) for t in texts]).astype(np.float64)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(texts))
    n_val = int(0.15 * len(texts))
    va, tr = perm[:n_val], perm[n_val:]
    Xtr, Xva = X[tr], X[va]
    Ytr = (ya[tr], ys[tr], yc[tr], yu[tr]); Yva = (ya[va], ys[va], yc[va], yu[va])

    def onehot(y, k):
        m = np.zeros((len(y), k)); m[np.arange(len(y)), y] = 1.0; return m
    Ptr = (onehot(Ytr[0], 8), onehot(Ytr[1], 8), onehot(Ytr[2], 8), Ytr[3].reshape(-1, 1))

    W1 = rng.normal(0, np.sqrt(2 / DIM), (DIM, HID)); b1 = np.zeros(HID)
    W2 = rng.normal(0, np.sqrt(2 / HID), (HID, OUT)) * 0.5; b2 = np.zeros(OUT)
    params = [W1, b1, W2, b2]
    m_adam = [np.zeros_like(p) for p in params]; v_adam = [np.zeros_like(p) for p in params]
    step_i = 0
    batch, epochs, lr, wd = 256, 35, 0.01, 1e-4
    for ep in range(epochs):
        order = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), batch):
            idx = order[s:s + batch]
            xb = Xtr[idx]
            Hpre = xb @ W1 + b1
            H = np.maximum(0, Hpre)
            logits = H @ W2 + b2
            G = np.zeros((len(idx), OUT))
            G[:, 0:8] = softmax(logits[:, 0:8]) - Ptr[0][idx]
            G[:, 8:16] = softmax(logits[:, 8:16]) - Ptr[1][idx]
            G[:, 16:24] = softmax(logits[:, 16:24]) - Ptr[2][idx]
            pu = 1 / (1 + np.exp(-logits[:, 24:25]))
            G[:, 24:25] = pu - Ptr[3][idx]
            G /= len(idx)
            gW2 = H.T @ G + wd * W2; gb2 = G.sum(axis=0)
            dH = (G @ W2.T) * (Hpre > 0)
            gW1 = xb.T @ dH + wd * W1; gb1 = dH.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            step_i += 1
            for k in range(4):
                m_adam[k] = 0.9 * m_adam[k] + 0.1 * grads[k]
                v_adam[k] = 0.999 * v_adam[k] + 0.001 * grads[k] ** 2
                mh = m_adam[k] / (1 - 0.9 ** step_i); vh = v_adam[k] / (1 - 0.999 ** step_i)
                params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            W1, b1, W2, b2 = params
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep + 1}/{epochs} val:", {k: round(v, 3) for k, v in evaluate(Xva, Yva, W1, b1, W2, b2).items()})

    def quantize(W):
        scale = float(np.abs(W).max()) / 127.0 or 1.0
        q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
        return q, scale
    q1, s1 = quantize(W1); q2, s2 = quantize(W2)
    dq1, dq2 = q1.astype(np.float64) * s1, q2.astype(np.float64) * s2
    print("quantized val:", {k: round(v, 3) for k, v in evaluate(Xva, Yva, dq1, b1, dq2, b2).items()})
    print(f"dataset: {len(texts)} examples (val {len(va)})")

    weights = {
        'dim': DIM, 'hidden': HID,
        'w1': base64.b64encode(q1.tobytes()).decode(), 's1': round(s1, 8),
        'b1': [round(float(x), 5) for x in b1],
        'w2': base64.b64encode(q2.tobytes()).decode(), 's2': round(s2, 8),
        'b2': [round(float(x), 5) for x in b2],
    }
    (HERE / 'nn-weights.json').write_text(json.dumps(weights), encoding='utf-8')
    html_path = HERE / 'index.html'
    html = html_path.read_text(encoding='utf-8')
    block = '/*NN_WEIGHTS_START*/\nconst NN_WEIGHTS = ' + json.dumps(weights) + ';\n/*NN_WEIGHTS_END*/'
    html2, n = re.subn(r'/\*NN_WEIGHTS_START\*/.*?/\*NN_WEIGHTS_END\*/', lambda _: block, html, count=1, flags=re.S)
    if n != 1:
        raise SystemExit('NN_WEIGHTS markers not found in index.html')
    html_path.write_text(html2, encoding='utf-8')
    print(f"embedded weights into index.html ({len(block) // 1024} KB block), sidecar nn-weights.json written")

    probes = [
        "Singer announces world tour dates",
        "Actor wins Oscar for acclaimed film role",
        "Cat rescued from tree by firefighters",
        "Airline resumes flights after long grounding",
        "Ship carries aid supplies to coastal village",
        "Supermarket shooter convicted on federal charges",
        "Singer releases new album amid cheers",
        "Dog wins national obedience championship",
    ]
    for pr in probes:
        x = features(pr).reshape(1, -1)
        _, pa, ps, pc, pu = forward(x, dq1, b1, dq2, b2)
        print(f"probe: {pr!r} -> actor={ACTORS[int(pa.argmax())]} setting={SETTINGS[int(ps.argmax())]} "
              f"action={ACTIONS[int(pc.argmax())]} urgency={pu[0, 0]:.2f}")

if __name__ == '__main__':
    main()
