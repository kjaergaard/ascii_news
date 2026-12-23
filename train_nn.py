#!/usr/bin/env python3
"""Train the tiny headline -> slots neural network for the ASCII animator.

Features (identical in index.html): words + char 3-5 grams + word bigrams over
stopword-filtered tokens, FNV-1a hashed into 2048 dims, multiplied per-bucket
by IDF weights (computed over the training corpus, exported in the weights),
then L2-normalized.
Model: 2048 -> 64 (ReLU) -> actor(8) + setting(8) + action(8) + urgency(1).
Trained with NumPy (Adam), int8-quantized, embedded into index.html between
the NN_WEIGHTS markers (and written to nn-weights.json for inspection).

Run: py -3.14 train_nn.py
"""
import base64
import html as _html
import json
import random
import re
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DIM, HID, OUT = 2048, 64, 25
ACTORS = ['person', 'animal', 'air', 'land', 'sea', 'robot', 'group', 'object']
SETTINGS = ['city', 'coast', 'forest', 'snow', 'stage', 'space', 'night', 'indoor']
ACTIONS = ['idle', 'celebrate', 'wave', 'travel', 'rise', 'fall', 'shake', 'meet']

# ---------------- feature extraction (mirror of nnFeatures in index.html) ----------------
# JS mirror contract (Agent B): lowercase, keep [a-z0-9\s], drop STOPWORDS,
# then w:/c3-5:/b: features over the filtered token sequence, FNV-1a hashed
# into DIM buckets, raw counts * idf[bucket], then L2-normalize.
STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'if', 'then', 'else', 'when', 'while',
    'as', 'at', 'by', 'for', 'from', 'in', 'into', 'of', 'off', 'on', 'onto',
    'out', 'over', 'to', 'up', 'down', 'with', 'without', 'about', 'after',
    'before', 'between', 'through', 'under', 'above', 'below',
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'has', 'have', 'had',
    'having', 'do', 'does', 'did', 'doing', 'will', 'would', 'shall', 'should',
    'can', 'could', 'may', 'might', 'must',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'its', 'our', 'their', 'this', 'that', 'these', 'those',
    'there', 'here', 'what', 'which', 'who', 'whom', 'how', 'why',
    'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
    'just', 'also', 'say', 'says', 'said',
}

def hash_str(s: str) -> int:
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h % DIM

def feature_names(text: str):
    words = [w for w in re.sub(r'[^a-z0-9\s]', ' ', text.lower()).split()
             if w not in STOPWORDS]
    names = []
    for w in words:
        names.append('w:' + w)
        pw = '#' + w + '#'
        for n in (3, 4, 5):
            for i in range(len(pw) - n + 1):
                names.append('c%d:%s' % (n, pw[i:i + n]))
    for i in range(len(words) - 1):
        names.append('b:%s_%s' % (words[i], words[i + 1]))
    return names

def compute_idf(texts) -> np.ndarray:
    """idf[bucket] = log((1+N)/(1+df)) + 1 over the given training texts."""
    n = len(texts)
    df = np.zeros(DIM, dtype=np.int64)
    for t in texts:
        for b in {hash_str(f) for f in feature_names(t)}:
            df[b] += 1
    idf = np.log((1 + n) / (1 + df)) + 1.0
    return np.round(idf, 6)  # train with exactly the exported precision

def features(text: str, idf: np.ndarray = None) -> np.ndarray:
    x = np.zeros(DIM, dtype=np.float64)
    for f in feature_names(text):
        x[hash_str(f)] += 1.0
    if idf is not None:
        x *= idf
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
    'air': ['plane', 'airline', 'aircraft', 'jet', 'flight', 'helicopter', 'airliner', 'seaplane', 'glider', 'blimp', 'rocket', 'starship', 'missile', 'spacecraft'],
    'land': ['car', 'train', 'bus', 'truck', 'bike', 'motorbike', 'taxi', 'van', 'tram', 'scooter', 'lorry', 'ambulance'],
    'sea': ['ship', 'boat', 'ferry', 'yacht', 'tanker', 'submarine', 'vessel', 'barge', 'canoe', 'sailboat', 'cargo ship'],
    'robot': ['robot', 'android', 'automaton', 'cyborg', 'mechanoid', 'service robot', 'humanoid', 'chip', 'processor', 'semiconductor',
              'ai', 'model', 'software', 'app', 'algorithm', 'chatbot', 'ai assistant', 'ai model'],
    'group': ['team', 'group', 'students', 'protesters', 'crowd', 'workers', 'farmers', 'supporters', 'fans',
              'choir', 'orchestra', 'villagers', 'audience', 'crew', 'performers', 'dancers'],
    'object': ['statue', 'painting', 'telescope', 'microscope', 'artefact', 'sculpture', 'relic', 'exhibit', 'jewel', 'comet'],
}
SETTING_BANKS = {
    'city': ['the city centre', 'downtown', 'the capital', 'a busy street', 'the town square', 'the high street', 'a crowded market square', 'the city'],
    'coast': ['the coast', 'the beach', 'an island', 'the open sea', 'the shoreline', 'a coastal town', 'the seaside', 'a river port'],
    'forest': ['the rainforest', 'a forest', 'the jungle', 'the woods', 'a national park', 'the Amazon', 'deep in the countryside', 'a nature reserve', 'a tree', 'trees', 'woodland clearing'],
    'snow': ['the Arctic', 'a snowy village', 'the frozen north', 'an ice field', 'the winter mountains', 'a blizzard-hit town'],
    'stage': ['the red carpet', 'a film premiere', 'a concert stage', 'an awards ceremony', 'a Hollywood premiere', 'a music festival', 'the Grammys', 'the Oscars', 'a theatre stage', 'a world tour', 'on tour', 'a concert tour'],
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
# Implicit setting cues: a bare topic noun (ocean/beach/tree/stage...) wrapped
# in a random preposition, so the setting must be inferred from the topic word
# alone instead of an explicit setting phrase like "the coast".
IMPLICIT_TOPICS = {
    'city': ['street', 'traffic', 'skyscraper', 'subway', 'pavement'],
    'coast': ['ocean', 'beach', 'shore', 'seashore', 'harbour', 'surf'],
    'forest': ['tree', 'trees', 'woodland', 'canopy', 'undergrowth'],
    'snow': ['snowfall', 'ice', 'blizzard', 'frost', 'snowdrift'],
    'stage': ['stage', 'spotlight', 'premiere', 'concert', 'auditorium'],
    'space': ['orbit', 'moon', 'mars', 'planet', 'starlight'],
    'night': ['nightfall', 'darkness', 'moonlight', 'midnight'],
    'indoor': ['ward', 'classroom', 'office', 'museum hall', 'laboratory', 'kitchen'],
}
IMPLICIT_PREPS = ['by the', 'near the', 'at the', 'on the', 'in the', 'beside the', 'among the', 'under the']

def implicit_setting(setting: str, rng: random.Random) -> str:
    return '%s %s' % (rng.choice(IMPLICIT_PREPS), rng.choice(IMPLICIT_TOPICS[setting]))

# Passive verb phrases per action ("X was ..."), used by the passive template.
PASSIVE_BANKS = {
    'idle': ['was pictured', 'was seen', 'was spotted', 'was photographed'],
    'celebrate': ['was crowned champion', 'was declared winner', 'was hailed in victory', 'was celebrated'],
    'wave': ['was seen waving', 'was greeted by fans', 'was welcomed', 'was seen greeting fans'],
    'travel': ['was seen travelling', 'was flown in', 'was seen on the move', 'was crossing'],
    'rise': ['was unveiled', 'was launched', 'was seen rising', 'was lifted off'],
    'fall': ['was seen falling', 'was filmed dropping', 'was reported fallen'],
    'shake': ['was seen shaking', 'was filmed trembling', 'was reported shaking'],
    'meet': ['was seen meeting officials', 'was hosted', 'was pictured with officials', 'was seen in talks'],
}
# Slot-independent quote noise and number tails (never correlated with a slot).
QUOTE_FRAGMENTS = ['what a moment', 'amazing scenes here', 'incredible scenes', 'unbelievable', 'a wonderful sight', 'great to see']
QUOTE_TAILS = ['fans say', 'witnesses say', 'officials say', 'onlookers say', 'organisers say', 'one witness said']
NUMBERS = ['2', '3', '5', '12', '24', '50', '100', '300', '1000']
NUMBER_UNITS = ['hours', 'minutes', 'days']

STEP_FILLERS = ['under tight security', 'amid cheers', 'in emotional scenes', 'after weeks of planning', 'in front of crowds',
                'during the annual event', 'in a rare appearance', 'as cameras flash', 'in the rain', 'before a stunned crowd']
FILLERS = ['officials say', 'reports say', 'in a statement', 'after a long wait', 'for the first time', 'this morning',
           'onlookers say', 'in a surprise move', 'ahead of schedule', 'under the spotlight', 'in new pictures',
           'according to witnesses', 'say organisers', 'in the latest update', 'experts say', 'after years of work']
URGENCY_TAILS = ['as toll rises', 'amid emergency response', 'in fatal incident', 'as crisis deepens', 'after deadly attack', 'as victims are named']
ADJECTIVES = ['young', 'veteran', 'local', 'national', 'rising', 'beloved', 'award-winning', 'world-famous', None, None, None]

# Hand-labelled seed headlines: (headline, actor, setting, action, urgency)
SEEDS = []  # synthetic-only training; no hard-coded headlines

def cap1(s: str) -> str:
    return s[0].upper() + s[1:] if s else s

# ---------------- morphology variants (plurals, -ed/-ing verb forms) ----------------
VERB_FORMS = {  # 3rd-person singular -> (past, -ing)
    'wins': ('won', 'winning'), 'celebrates': ('celebrated', 'celebrating'),
    'triumphs': ('triumphed', 'triumphing'), 'lifts': ('lifted', 'lifting'),
    'secures': ('secured', 'securing'), 'claims': ('claimed', 'claiming'),
    'waves': ('waved', 'waving'), 'greets': ('greeted', 'greeting'),
    'arrives': ('arrived', 'arriving'), 'welcomes': ('welcomed', 'welcoming'),
    'returns': ('returned', 'returning'), 'travels': ('travelled', 'travelling'),
    'flies': ('flew', 'flying'), 'journeys': ('journeyed', 'journeying'),
    'sails': ('sailed', 'sailing'), 'drives': ('drove', 'driving'),
    'sets': ('set', 'setting'), 'crosses': ('crossed', 'crossing'),
    'tours': ('toured', 'touring'), 'launches': ('launched', 'launching'),
    'rises': ('rose', 'rising'), 'climbs': ('climbed', 'climbing'),
    'soars': ('soared', 'soaring'), 'emerges': ('emerged', 'emerging'),
    'ascends': ('ascended', 'ascending'), 'falls': ('fell', 'falling'),
    'drops': ('dropped', 'dropping'), 'collapses': ('collapsed', 'collapsing'),
    'crashes': ('crashed', 'crashing'), 'plunges': ('plunged', 'plunging'),
    'tumbles': ('tumbled', 'tumbling'), 'sinks': ('sank', 'sinking'),
    'shakes': ('shook', 'shaking'), 'trembles': ('trembled', 'trembling'),
    'shudders': ('shuddered', 'shuddering'), 'jolts': ('jolted', 'jolting'),
    'rattles': ('rattled', 'rattling'), 'sways': ('swayed', 'swaying'),
    'meets': ('met', 'meeting'), 'visits': ('visited', 'visiting'),
    'hosts': ('hosted', 'hosting'), 'negotiates': ('negotiated', 'negotiating'),
    'sits': ('sat', 'sitting'), 'holds': ('held', 'holding'),
    'appears': ('appeared', 'appearing'), 'poses': ('posed', 'posing'),
    'stands': ('stood', 'standing'), 'waits': ('waited', 'waiting'),
    'looks': ('looked', 'looking'),
}

def verb_variant(phrase: str, rng: random.Random, force: str = None) -> str:
    """Rewrite the first verb of a phrase as past or -ing (40% keep present)."""
    parts = phrase.split(' ', 1)
    first = parts[0]
    if first in ('is', 'are', 'was', 'were'):  # aux-led phrase ("is seen", ...)
        if force == 'ing':
            return 'being' + ((' ' + parts[1]) if len(parts) > 1 else '')
        if force == 'past':
            past_aux = {'is': 'was', 'are': 'were', 'was': 'was', 'were': 'were'}[first]
            return past_aux + ((' ' + parts[1]) if len(parts) > 1 else '')
        return phrase
    form = force or ('keep' if rng.random() < 0.4 else rng.choice(['past', 'ing']))
    if form == 'keep':
        return phrase
    if first in VERB_FORMS:
        new = VERB_FORMS[first][0 if form == 'past' else 1]
    else:  # generic fallback: strip 3rd-person -s, then -ed/-ing
        base = first[:-1] if first.endswith('s') else first
        if form == 'ing':
            new = base[:-1] + 'ing' if base.endswith('e') and not base.endswith('ee') else base + 'ing'
        else:
            new = base + 'd' if base.endswith('e') else base + 'ed'
    return new + ((' ' + parts[1]) if len(parts) > 1 else '')

def pluralize_phrase(phrase: str) -> str:
    parts = phrase.split(' ')
    w = parts[-1]
    if w.endswith('s'):
        return phrase
    if w.endswith('y') and len(w) > 1 and w[-2] not in 'aeiou':
        w = w[:-1] + 'ies'
    elif w.endswith(('x', 'z', 'ch', 'sh')):
        w += 'es'
    else:
        w += 's'
    parts[-1] = w
    return ' '.join(parts)

def synthetic(rng: random.Random, n: int):
    out = []
    templates = [  # classic shapes retained alongside the new headline shapes below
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
        noun_pl = pluralize_phrase(noun)
        # ~22% plural actor noun (with a plural-compatible determiner)
        if rng.random() < 0.22:
            a_core = ((adj + ' ') if adj else '') + noun_pl
            det = rng.choice(['', 'The '])
        else:
            a_core = ((adj + ' ') if adj else '') + noun
            det = rng.choice(['', 'The ', 'A '])
            if det == 'A ' and a_core[:1] in 'aeiou':
                det = 'An '
        a_phrase = det + a_core
        a_pl_phrase = ((adj + ' ') if adj else '') + noun_pl
        v_raw = rng.choice(ACTION_BANKS[action])
        v_phrase = verb_variant(v_raw, rng)
        # 65% explicit setting phrase, 35% implicit topic-noun setting
        if rng.random() < 0.65:
            s_phrase = rng.choice(SETTING_BANKS[setting])
        else:
            s_phrase = implicit_setting(setting, rng)
        kind = rng.random()
        if kind < 0.12:  # passive "X was ..."
            headline = "%s %s %s" % (cap1(a_phrase), rng.choice(PASSIVE_BANKS[action]), s_phrase)
        elif kind < 0.22:  # verb-first (inverted, or -ing fragment with clause)
            if rng.random() < 0.5 and v_raw.split(' ')[0] not in ('is', 'are', 'was', 'were'):
                headline = "%s %s %s" % (cap1(v_phrase), a_phrase, s_phrase)
            else:
                headline = "%s %s: %s %s" % (cap1(verb_variant(v_raw, rng, force='ing')), s_phrase,
                                             a_phrase, v_phrase)
        elif kind < 0.30:  # quoted speech tolerated (slot-independent quotes)
            if rng.random() < 0.5:
                headline = '"%s %s %s," %s' % (cap1(a_phrase), v_phrase, s_phrase, rng.choice(QUOTE_TAILS))
            else:
                headline = '%s %s %s: "%s"' % (cap1(a_phrase), v_phrase, s_phrase, rng.choice(QUOTE_FRAGMENTS))
        elif kind < 0.37:  # numbers (digit tokens, slot-independent)
            if rng.random() < 0.5:
                headline = "%s %s %s %s" % (rng.choice(NUMBERS), a_pl_phrase, v_phrase, s_phrase)
            else:
                headline = "%s %s %s in %s %s" % (cap1(a_phrase), v_phrase, s_phrase,
                                                  rng.choice(NUMBERS), rng.choice(NUMBER_UNITS))
        elif kind < 0.45:  # question form
            if rng.random() < 0.5:
                headline = "%s %s %s?" % (cap1(a_phrase), v_phrase, s_phrase)
            else:
                headline = "Is %s %s %s?" % (a_phrase, verb_variant(v_raw, rng, force='ing'), s_phrase)
        else:
            headline = rng.choice(templates).format(
                A=a_phrase, Acap=cap1(a_phrase),
                V=v_phrase, S=s_phrase,
                step=rng.choice(STEP_FILLERS),
                F=rng.choice(FILLERS), Fcap=cap1(rng.choice(FILLERS)),
                U=rng.choice(URGENCY_TAILS),
            )
        out.append((cap1(headline) if not headline[0].isupper() else headline, actor, setting, action, urgency))
    return out

def build_dataset():
    rng = random.Random(1234)
    data = list(SEEDS) + synthetic(rng, 12000)
    rng.shuffle(data)
    return data

# ---------------- silver real headlines (fetched at train time only) ----------------
# Same 9 feeds as index.html FEEDS / update-news.js. Titles are fetched and
# labelled in memory at train time; none are ever written into the repo.
FEEDS = [
    ('BBC World', 'https://feeds.bbci.co.uk/news/world/rss.xml', 30),
    ('BBC Top Stories', 'https://feeds.bbci.co.uk/news/rss.xml', 15),
    ('BBC Technology', 'https://feeds.bbci.co.uk/news/technology/rss.xml', 10),
    ('BBC Science', 'https://feeds.bbci.co.uk/news/science_and_environment/rss.xml', 10),
    ('BBC Business', 'https://feeds.bbci.co.uk/news/business/rss.xml', 10),
    ('BBC Entertainment', 'https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml', 10),
    ('Guardian World', 'https://www.theguardian.com/world/rss', 15),
    ('Guardian Film', 'https://www.theguardian.com/film/rss', 10),
    ('Guardian Music', 'https://www.theguardian.com/music/rss', 10),
]

# Port of SLOT_RULES from index.html (order matters: first hit in a table wins).
SLOT_RULES = {
    'actor': [
        ('animal', re.compile(r'\b(cat|dog|bird|horse|fish|shark|whale|bear|fox|deer|elephant|lion|tiger|monkey|pig|cow|sheep|goat|chicken|duck|owl|eagle|penguin|panda|koala|kangaroo|wolf|snake|frog|turtle|bee|butterfly)\b')),
        ('air', re.compile(r'\b(plane|airline|aircraft|jet|flight|helicopter|drone|rocket|starship|missile|spacecraft)\b')),
        ('land', re.compile(r'\b(car|train|bus|truck|bike|motorbike|taxi|van)\b')),
        ('sea', re.compile(r'\b(ship|boat|ferry|yacht|tanker|submarine|vessel)\b')),
        ('robot', re.compile(r'\b(robot|android|automaton)\b')),
        ('group', re.compile(r'\b(team|group|students|protesters|crowd|workers|farmers|supporters|fans|choir|orchestra)\b')),
    ],
    'setting': [
        ('stage', re.compile(r'\b(star|actor|actress|singer|musician|celebrity|film|movie|cinema|hollywood|premiere|album|concert|oscar|grammy|bafta|comedian|presenter)\b')),
        ('coast', re.compile(r'\b(sea|ocean|beach|island|coast|shore|river|lake)\b')),
        ('forest', re.compile(r'\b(forest|jungle|amazon|woods|rainforest|trees?)\b')),
        ('snow', re.compile(r'\b(snow|winter|arctic|ice|frozen|blizzard)\b')),
        ('space', re.compile(r'\b(space|moon|mars|orbit|astronaut|planet|rocket|starship)\b')),
        ('night', re.compile(r'\b(night|midnight|dark)\b')),
        ('indoor', re.compile(r'\b(hospital|school|office|home|house|museum|library|restaurant|shop|prison|jail|court|classroom)\b')),
    ],
    'action': [
        ('celebrate', re.compile(r'\b(wins?|won|victory|celebrat\w*|champion\w*|triumph\w*)\b')),
        ('wave', re.compile(r'\b(waves?|waving|greets?|welcomes?|arrives?|arriving)\b')),
        ('travel', re.compile(r'\b(travel\w*|flies|flying|flight|journey|sails?|sailing|drives?|trips?|returns?|returning|tours?)\b')),
        ('rise', re.compile(r'\b(launch\w*|rises?|rising|rose|climbs?|soars?|emerges?|emerging)\b')),
        ('fall', re.compile(r'\b(falls?|fell|falling|drops?|dropping|crash\w*|collaps\w*|plunges?)\b')),
        ('shake', re.compile(r'\b(shakes?|shaking|trembles?|alarms?|emergency|crisis)\b')),
        ('meet', re.compile(r'\b(meets?|meeting|summit|visits?|hosts?)\b')),
    ],
    'urgency': re.compile(r'\b(kill\w*|dead|death|dies|dying|war|attack\w*|crisis|emergency|disaster|fatal\w*|victims?)\b'),
}

def _rule_hit(s_lower: str, table):
    for value, rx in table:
        if rx.search(s_lower):
            return value
    return None

def silver_label(title: str):
    """Explicit-hit labels only: a head is None (masked out) unless its rule
    table hits. The JS stage->wave tweak and the person/city/idle defaults are
    NOT explicit hits, so they stay masked. Urgency is always labelled."""
    s = title.lower()
    actor = _rule_hit(s, SLOT_RULES['actor'])
    setting = _rule_hit(s, SLOT_RULES['setting'])
    action = _rule_hit(s, SLOT_RULES['action'])
    urgency = 1 if SLOT_RULES['urgency'].search(s) else 0
    mask = (actor is not None, setting is not None, action is not None, True)
    return actor, setting, action, urgency, mask

def _parse_feed_titles(xml_text: str, cap: int):
    chunks = re.findall(r'<item>(.*?)</item>', xml_text, re.S | re.I)
    if not chunks:
        chunks = re.findall(r'<entry>(.*?)</entry>', xml_text, re.S | re.I)
    if not chunks:
        chunks = re.findall(r'<title>(.*?)</title>', xml_text, re.S | re.I)[1:]
    titles, seen = [], set()
    for chunk in chunks:
        m = re.search(r'<title[^>]*>(.*?)</title>', chunk, re.S | re.I)
        raw = m.group(1) if m else chunk
        raw = raw.replace('<![CDATA[', '').replace(']]>', '')
        title = re.sub(r'\s+', ' ', _html.unescape(re.sub(r'<[^>]+>', ' ', raw))).strip()
        if len(title) < 10 or title in seen:
            continue
        seen.add(title)
        titles.append(title)
        if len(titles) >= cap:
            break
    return titles

def fetch_silver():
    """Fetch the 9 feeds, dedupe, keep only headlines with >=1 explicit hit.
    Returns [(title, actor|None, setting|None, action|None, urgency, mask)]."""
    all_titles, seen, failed = [], set(), []
    for label, url, cap in FEEDS:
        try:
            req = urllib.request.Request(url, headers={
                'User-Agent': 'ascii-news-animator/1.0 (train_nn silver labelling)',
                'Accept': 'application/rss+xml, application/xml, text/xml',
            })
            with urllib.request.urlopen(req, timeout=12) as resp:
                xml_text = resp.read().decode('utf-8', 'replace')
            titles = _parse_feed_titles(xml_text, cap)
            if len(titles) < 3:
                raise ValueError('too few headlines (%d)' % len(titles))
        except Exception as e:
            failed.append(label)
            print('silver feed failed: %s (%s)' % (label, e))
            continue
        for t in titles:
            key = re.sub(r'[^a-z0-9]', '', t.lower())
            if key not in seen:
                seen.add(key)
                all_titles.append(t)
    labelled = []
    for t in all_titles:
        lab = silver_label(t)
        if any(lab[4][:3]):
            labelled.append((t,) + lab)
    print('silver: fetched %d deduped headlines from %d/%d feeds (%d failed), %d with >=1 explicit slot hit'
          % (len(all_titles), len(FEEDS) - len(failed), len(FEEDS), len(failed), len(labelled)))
    if not labelled:
        print('silver unavailable (no usable labelled headlines); continuing synthetic-only')
    return labelled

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

def evaluate_masked(X, labels, masks, W1, b1, W2, b2):
    """Per-head accuracy on explicitly-labelled rows only: {head: (acc|None, n)}."""
    _, pa, ps, pc, pu = forward(X, W1, b1, W2, b2)
    ya, ys, yc, yu = labels
    ma, ms, mc, mu = masks
    def accm(P, y, m):
        n = int(m.sum())
        return (float((P.argmax(axis=1)[m] == y[m]).mean()) if n else None, n)
    return {
        'actor': accm(pa, ya, ma), 'setting': accm(ps, ys, ms),
        'action': accm(pc, yc, mc),
        'urgency': (float(((pu[:, 0] >= 0.5).astype(int)[mu] == yu[mu]).mean()) if mu.sum() else None, int(mu.sum())),
    }

def fmt_masked(res) -> str:
    return '{' + ', '.join('%s=%s (n=%d)' % (k, 'n/a' if v[0] is None else round(v[0], 3), v[1])
                            for k, v in res.items()) + '}'

def main():
    data = build_dataset()  # synthetic: (text, actor, setting, action, urgency)
    silver = fetch_silver()  # silver: (text, actor|None, setting|None, action|None, urgency, mask)
    rng_silver = random.Random(777)
    rng_silver.shuffle(silver)
    n_silver_test = max(1, int(round(0.15 * len(silver)))) if len(silver) >= 2 else 0
    silver_test, silver_train = silver[:n_silver_test], silver[n_silver_test:]

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(data))
    n_val = int(0.15 * len(data))
    va, tr = perm[:n_val], perm[n_val:]

    # IDF over the training corpus only: synthetic train + silver train (unique).
    idf_texts = [data[i][0] for i in tr] + [r[0] for r in silver_train]
    idf = compute_idf(idf_texts)

    def synth_X(rows):
        if not rows:
            return np.empty((0, DIM), dtype=np.float32)
        return np.stack([features(r[0], idf) for r in rows]).astype(np.float32)

    Xtr_s = synth_X([data[i] for i in tr]); Xva = synth_X([data[i] for i in va])
    Xsi_tr = synth_X(silver_train); Xsi_te = synth_X(silver_test)

    def synth_Y(rows):
        return (np.array([ACTORS.index(r[1]) for r in rows]),
                np.array([SETTINGS.index(r[2]) for r in rows]),
                np.array([ACTIONS.index(r[3]) for r in rows]),
                np.array([r[4] for r in rows], dtype=np.float64))

    def silver_Y(rows):
        # None heads encoded as dummy 0; their masks (below) zero their loss.
        return (np.array([ACTORS.index(r[1]) if r[1] else 0 for r in rows]),
                np.array([SETTINGS.index(r[2]) if r[2] else 0 for r in rows]),
                np.array([ACTIONS.index(r[3]) if r[3] else 0 for r in rows]),
                np.array([r[4] for r in rows], dtype=np.float64))

    def silver_M(rows):
        cols = list(zip(*[r[5] for r in rows])) if rows else ([], [], [], [])
        return tuple(np.array(c, dtype=np.float64).reshape(-1, 1) for c in cols)

    Ytr_s = synth_Y([data[i] for i in tr]); Yva = synth_Y([data[i] for i in va])
    Ysi_tr = silver_Y(silver_train); Ysi_te = silver_Y(silver_test)
    Msi_tr = silver_M(silver_train); Msi_te = silver_M(silver_test)
    n_synth_tr = len(Xtr_s)
    Mtr_s = tuple(np.ones((n_synth_tr, 1)) for _ in range(4))

    # Training rows: synthetic train + silver train duplicated x2 (masked heads).
    if len(silver_train):
        Xtr = np.concatenate([Xtr_s, Xsi_tr, Xsi_tr])
        Ytr = tuple(np.concatenate([Ytr_s[k], Ysi_tr[k], Ysi_tr[k]]) for k in range(4))
        Mtr = tuple(np.concatenate([Mtr_s[k], Msi_tr[k], Msi_tr[k]]) for k in range(4))
    else:
        Xtr, Ytr, Mtr = Xtr_s, Ytr_s, Mtr_s

    def onehot(y, k):
        m = np.zeros((len(y), k)); m[np.arange(len(y)), y] = 1.0; return m
    Ptr = (onehot(Ytr[0], 8), onehot(Ytr[1], 8), onehot(Ytr[2], 8), Ytr[3].reshape(-1, 1))

    W1 = rng.normal(0, np.sqrt(2 / DIM), (DIM, HID)); b1 = np.zeros(HID)
    W2 = rng.normal(0, np.sqrt(2 / HID), (HID, OUT)) * 0.5; b2 = np.zeros(OUT)
    params = [W1, b1, W2, b2]
    m_adam = [np.zeros_like(p) for p in params]; v_adam = [np.zeros_like(p) for p in params]
    step_i = 0
    batch, epochs, lr, wd = 256, 50, 0.01, 1e-4
    for ep in range(epochs):
        order = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), batch):
            idx = order[s:s + batch]
            xb = Xtr[idx]
            Hpre = xb @ W1 + b1
            H = np.maximum(0, Hpre)
            logits = H @ W2 + b2
            G = np.zeros((len(idx), OUT))
            # Masked per-head loss: synthetic rows mask=1 everywhere; silver
            # rows contribute gradient only on explicitly-labelled heads.
            G[:, 0:8] = (softmax(logits[:, 0:8]) - Ptr[0][idx]) * Mtr[0][idx]
            G[:, 8:16] = (softmax(logits[:, 8:16]) - Ptr[1][idx]) * Mtr[1][idx]
            G[:, 16:24] = (softmax(logits[:, 16:24]) - Ptr[2][idx]) * Mtr[2][idx]
            pu = 1 / (1 + np.exp(-logits[:, 24:25]))
            G[:, 24:25] = (pu - Ptr[3][idx]) * Mtr[3][idx]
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
    print("synthetic val (float):", {k: round(v, 3) for k, v in evaluate(Xva, Yva, W1, b1, W2, b2).items()},
          f"(n={len(va)})")
    print("synthetic val (quantized int8):",
          {k: round(v, 3) for k, v in evaluate(Xva, Yva, dq1, b1, dq2, b2).items()}, f"(n={len(va)})")
    if len(silver_test):
        Mte = tuple(m.reshape(-1).astype(bool) for m in Msi_te)
        print("silver held-out (explicit labels only, float):",
              fmt_masked(evaluate_masked(Xsi_te, Ysi_te, Mte, W1, b1, W2, b2)),
              f"(headlines n={len(silver_test)})")
        print("silver held-out (explicit labels only, quantized int8):",
              fmt_masked(evaluate_masked(Xsi_te, Ysi_te, Mte, dq1, b1, dq2, b2)),
              f"(headlines n={len(silver_test)})")
    else:
        print("silver held-out: unavailable (no silver test rows)")
    print(f"dataset: synthetic {len(data)} (train {len(tr)}, val {len(va)}); "
          f"silver labelled {len(silver)} (train {len(silver_train)} x2 duplicated, test {len(silver_test)})")

    weights = {
        'dim': DIM, 'hidden': HID,
        'w1': base64.b64encode(q1.tobytes()).decode(), 's1': round(s1, 8),
        'b1': [round(float(x), 5) for x in b1],
        'w2': base64.b64encode(q2.tobytes()).decode(), 's2': round(s2, 8),
        'b2': [round(float(x), 5) for x in b2],
        'idf': [round(float(x), 6) for x in idf],
        'stopwords': sorted(STOPWORDS),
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
        f"{ACTOR_BANKS['person'][0]} {ACTION_BANKS['wave'][0]} {SETTING_BANKS['stage'][0]}",
        f"{ACTOR_BANKS['animal'][0]} {ACTION_BANKS['celebrate'][0]} {SETTING_BANKS['city'][0]}",
        f"{ACTOR_BANKS['air'][0]} {ACTION_BANKS['travel'][0]} {SETTING_BANKS['coast'][0]}",
        f"{ACTOR_BANKS['sea'][0]} {ACTION_BANKS['travel'][0]} {SETTING_BANKS['coast'][1]}",
    ]
    for pr in probes:
        x = features(pr, idf).reshape(1, -1)
        _, pa, ps, pc, pu = forward(x, dq1, b1, dq2, b2)
        print(f"probe: {pr!r} -> actor={ACTORS[int(pa.argmax())]} setting={SETTINGS[int(ps.argmax())]} "
              f"action={ACTIONS[int(pc.argmax())]} urgency={pu[0, 0]:.2f}")

if __name__ == '__main__':
    main()
