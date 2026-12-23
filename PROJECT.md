# ASCII News Animator

Screen-only web page (GitHub Pages) that turns live news headlines into
looping ASCII cartoons on a 60×20 character canvas. No visible controls:
it auto-plays, advances every 10 seconds, and refreshes its news by itself.

## Files

| File | Job |
|---|---|
| `index.html` | The whole app: page shell, tiny-NN inference (`nnFeatures`/`nnPredict`; stopword-filtered, IDF-weighted hashed features), slot rules (`understand`), generic animation engine (`backdrop`, `drawActor`, `compose`; big primary sprites, wardrobe variants, actor nameplates, slot-selected props), feed fetching/render loop, embedded NN weights (one ~195 KB line between the `NN_WEIGHTS` markers). Ships with `const news=[]` — headlines are fetched, never baked into the repo file. |
| `train_nn.py` | Trains the slot network (2048-dim hashing features with stopwords + IDF → 64-unit hidden layer → actor/setting/action/urgency heads) on synthetic word-bank headlines plus silver-labelled live feed headlines fetched at train time, with NumPy/Adam; quantizes to int8 (with `idf`/`stopwords` in the payload), embeds weights into `index.html` and writes `nn-weights.json` sidecar. Run: `py -3.14 train_nn.py`. |
| `update-news.js` | Fetches the 9 feeds in parallel, dedupes/interleaves to 60 headlines, writes the generated list into `index.html`. Run by GitHub Actions every 6 hours (`--once`, into the deploy artifact only) or locally as a daemon. Do not commit a locally generated list back — the repo file stays empty. |
| `enrich.js` | Deploy-time Groq enrichment: batches the filled headline list to a model (env `GROQ_API_KEY`, optional `GROQ_MODEL`, `GROQ_FIXTURE` response stub for local tests), schema-validates per-headline animation scripts (slots/label/captions) and injects them between the `HEADLINES_DATA` markers in the artifact copy of `index.html`. Skips gracefully (exit 0) without a key. Run: `node enrich.js --once` after `update-news.js --once`. |
| `.github/workflows/update.yml` | Every 6 hours (cron `17 */6 * * *` UTC), on push to `main`, or manually: run `update-news.js --once` then `enrich.js --once` (Groq, secret-gated), deploy `index.html` to GitHub Pages. |
| `AGENTS.md` | Working rules for agents on this project. Read it first. |
| `nn-weights.json` | Generated sidecar for inspection (gitignored; the embedded copy in `index.html` is authoritative). |

## How it works

1. On load the page shows a "Waiting for headlines" placeholder scene and
   fetches 9 feeds (BBC World/Top/Technology/Science/Business/Entertainment,
   Guardian World/Film/Music) via CORS proxies in parallel, merged and
   deduped to 60. It re-fetches every 10 minutes and when the tab becomes
   visible again after 10+ minutes. If every fetch fails, the placeholder
   stays (the deployed artifact carries a list baked by Actions every 6h).
2. `understand(headline)` extracts slots — actor, setting, action, urgency —
   from the tiny embedded neural network (2048 hashed features, stopwords
   removed, IDF-weighted; JS mirrors `train_nn.py` exactly) — or, when the
   deploy artifact carries a validated Groq-enriched entry for the exact
   headline (`HEADLINES_DATA`), from that entry (conf 1, carries label +
   captions) — merged with dictionary rules: explicit actor/setting keyword
   hits win (near-certain), the NN leads on action and fills gaps at
   confidence ≥ 0.6. Death/violence words force urgency > 0.65, which
   routes to the BREAKING treatment (helicopter, sirens, pulsing rings)
   regardless of other slots.
3. `compose()` renders every headline the same way: a backdrop by setting
   (city/coast/forest/snow/stage/space/night/indoor) plus `SETTING_PROPS`
   foreground pieces, a large primary actor sprite (wardrobe variant chosen
   by keyword: dress/suit/uniform/plain) with motion by action
   (patrol/glide/wave/celebrate/rise/fall/shake/meet, backdrop parallax on
   travel), an actor nameplate where a label word matches, and at most one
   slot-selected generic prop (chart/screen/podium/tower/snowman/ball via
   `PROP_RULES` keyword data + shared `PROP_DRAW` drawers; screen/podium/
   chart force a person actor when the headline has no animal word).
   Celebrities are person + stage (red carpet, cameras, waving);
   animals/vehicles/robots/groups come from the same actor registry.
   Per-headline randomness is seeded by headline hash, so paused frames
   are stable; static prop placement is a pure function of setting
   (no rng), particles only move while playing.
4. Invisible input only: Space = pause/play, ←/→ = previous/next headline,
   R = restart + force news refresh, F or double-click = fullscreen.
   URL params: `?q=<headline>&at=<seconds>&paused=1` for a frozen frame.

## Key decisions

- **Static only.** GitHub Pages serves files; all intelligence is either
  in-browser JS (NN inference, ~1 ms/headline) or in Actions at deploy
  time (feed fetching). No API keys anywhere — BBC RSS has no CORS header,
  hence the proxy chain (AllOrigins → rss2json → direct).
- **Single-file deploy.** The workflow copies only `index.html`, so NN
  weights are embedded in it (regenerate with `train_nn.py`, never by hand).
- **AI enrichment is deploy-time only.** Groq runs in Actions with the key
  in repo secrets (`GROQ_API_KEY`); the public page never calls a model API
  and contains no key. Missing/invalid enrichment falls back to the
  embedded NN, so deploys never block on the provider. (GitHub Models was
  the original idea but was retired 30 Jul 2026; its successor Foundry is
  paid Azure.)
- **No hard-coded news or scenes.** The repo file ships `const news=[]`;
  topics are not hand-drawn scenes but slot combinations. Word banks in
  `train_nn.py` / rule dictionaries in `index.html` are vocabulary, kept
  deliberately broader in the trainer so the NN generalises beyond them.
- **Deterministic.** Same headline → same slots (NN + rules) → same
  composition (seeded); the only intentional randomness is particle effects
  while playing.

## Checking changes

- Trainer: `py -3.14 train_nn.py` prints synthetic held-out accuracy plus
  silver held-out accuracy on explicitly-labelled real headlines (small n —
  indicative only; urgency is noisy by design).
- Browser: open `index.html`, wait for the list to fill (`news.length` in
  devtools console → 60), step with → and confirm scenes change; test
  offline understanding via `understand('...')` in the console.
- Ad-hoc Playwright checks were used during development (kept outside the
  repo in `%LOCALAPPDATA%\Temp\opencode\ascii-test\`, latest:
  `test_slots_v2.py` — slot distribution, understanding probes, motion
  diffs, offline check); there is no permanent test suite yet.
- Groq enrichment: temp-copy fixture run (`update-news.js --once` then
  `GROQ_FIXTURE=<response.json> node enrich.js --once`) verifies injection
  and validation without a key; live enrichment needs the repo secret.

## Unfinished / next candidates

- **Push pending:** local commits ahead of GitHub (see `git log`) deploy
  only on push to `main`.
- **`index.html` is ~800 lines and `train_nn.py` ~640** (over the 300-line
  guideline): split candidates — engine (sprites/backdrop/drawActor/compose)
  and NN (features/inference/rules) into their own JS files (workflow then
  copies them too); trainer dataset/model/export into separate modules.
- **Permanent tests:** promote the ad-hoc Playwright checks into a
  `tests/` script in the repo (classification probes, motion diffs,
  offline slots).
- **NN retraining cadence:** manual via `train_nn.py` when banks/data
  change; the 6-hourly workflow only refreshes headlines, not weights.
- **Known cosmetic quirks:** screen-prop scenes can still carry a
  stage-flavoured caption (mood reads raw slots), and `fall` action sinks
  the person behind the ticker row; space/rocket motion diff is low
  (1.3%/0.5 s) because samples sit past the launch ease.
- **Groq secret (user action):** create a free Groq API key and add it as
  repo secret `GROQ_API_KEY` (Settings → Secrets → Actions) before the
  first enriched deploy; until then the enrich step skips gracefully and
  the NN path renders everything.
