// Run with Node 18 or newer:  node enrich.js --once [--file <path>]
// Deploy-time enrichment (GitHub Actions, every 6h): asks Groq for a
// per-headline animation script and bakes it into index.html between the
// HEADLINES_DATA markers. The browser never calls Groq (no key in client
// code); when enrichment is unavailable the embedded NN remains the
// fallback, so every skip/failure path below leaves a usable page.
// Local tests: set GROQ_FIXTURE to a file holding a raw Groq
// chat-completion response JSON instead of making the network call.
const fs = require('fs');
const path = require('path');

const MARKER_START = '/*HEADLINES_DATA_START*/';
const MARKER_END = '/*HEADLINES_DATA_END*/';
const GROQ_URL = 'https://api.groq.com/openai/v1/chat/completions';
const BATCH_SIZE = 20;
const TIMEOUT_MS = 60000;

const ACTORS = new Set(['person', 'animal', 'air', 'land', 'sea', 'robot', 'group', 'object']);
const SETTINGS = new Set(['city', 'coast', 'forest', 'snow', 'stage', 'space', 'night', 'indoor']);
const ACTIONS = new Set(['idle', 'celebrate', 'wave', 'travel', 'rise', 'fall', 'shake', 'meet']);

const SYSTEM_PROMPT = [
  'You annotate news headlines for a looping ASCII animation.',
  'Return only JSON of the form {"items":[{"i":0,"actor":"person","setting":"city","action":"idle","urgency":0.0,"label":"SUMMIT","captions":["beat one","beat two","beat three"]}]} with exactly one item per input item, preserving its "i".',
  'actor must be one of: person|animal|air|land|sea|robot|group|object (person = a human; animal = a creature; air = aircraft/drone in the air; land = a vehicle on land; sea = a vessel; robot = a machine/robot; group = a crowd or team; object = a thing).',
  'setting must be one of: city|coast|forest|snow|stage|space|night|indoor.',
  'action must be one of: idle|celebrate|wave|travel|rise|fall|shake|meet.',
  'urgency is the likelihood of death, violence or disaster in the headline, a number from 0 to 1.',
  'label is a short uppercase subject word or words (max 12 characters), or "" if none fits.',
  'captions are exactly 3 short phase captions (max 28 characters each) describing the beginning, middle and end of the scene.',
].join('\n');

function parseArgs(argv) {
  let file = null;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--file' && i + 1 < argv.length) file = argv[++i];
    else if (argv[i].startsWith('--file=')) file = argv[i].slice('--file='.length);
  }
  return {
    once: argv.includes('--once'),
    file: file ? path.resolve(file) : path.join(__dirname, 'index.html'),
  };
}

// Read the `const news=[...];` array literal out of the target file.
function extractHeadlines(html) {
  const m = html.match(/const\s+news\s*=\s*/);
  if (!m) throw new Error('headline list pattern (const news=...) not found');
  const start = html.indexOf('[', m.index + m[0].length);
  if (start < 0) throw new Error('headline list pattern (const news=...) not found');
  let depth = 0, inString = false, escaped = false;
  for (let i = start; i < html.length; i++) {
    const ch = html[i];
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inString = false;
    } else if (ch === '"') inString = true;
    else if (ch === '[') depth++;
    else if (ch === ']' && --depth === 0) {
      const parsed = JSON.parse(html.slice(start, i + 1));
      if (!Array.isArray(parsed)) throw new Error('const news is not an array');
      return parsed.filter(s => typeof s === 'string');
    }
  }
  throw new Error('unterminated const news array');
}

// A Groq chat-completion response (live or fixture) -> {"items":[...]}.
// Reads message.content only; any reasoning_content (gpt-oss reasoning
// models) is ignored on purpose -- the JSON answer lives in content.
function parseCompletion(data) {
  if (Array.isArray(data)) return { items: data };
  if (!data || typeof data !== 'object') throw new Error('response is not a JSON object');
  if (!Array.isArray(data.choices)) {
    if (Array.isArray(data.items)) return data;
    throw new Error('response has no choices[0].message.content');
  }
  const content = data.choices[0] && data.choices[0].message && data.choices[0].message.content;
  if (content == null) throw new Error('response has no choices[0].message.content');
  const parsed = typeof content === 'string' ? JSON.parse(content) : content;
  if (Array.isArray(parsed)) return { items: parsed };
  if (parsed && Array.isArray(parsed.items)) return parsed;
  throw new Error('model content has no items array');
}

function isModelNotFound(err) {
  return !!err && (err.status === 404 || /model_not_found/.test(String(err.body || '') + ' ' + String(err.message || '')));
}

async function callGroq(apiKey, model, batch) {
  const isReasoning = model.startsWith('openai/gpt-oss');
  const payload = {
    model,
    response_format: { type: 'json_object' },
    // Reasoning models spend part of the budget thinking before answering,
    // so a batch of 20 needs at least 4096 output tokens to fit the JSON.
    ...(isReasoning ? { max_completion_tokens: 4096 } : { max_tokens: 4096 }),
    messages: [
      { role: 'system', content: SYSTEM_PROMPT },
      { role: 'user', content: JSON.stringify({ items: batch }) },
    ],
  };
  // gpt-oss reasoning models reject/ignore temperature inconsistently
  // across providers, so omit it for those; keep 0.2 for the rest.
  if (!isReasoning) payload.temperature = 0.2;
  const res = await fetch(GROQ_URL, {
    method: 'POST',
    signal: AbortSignal.timeout(TIMEOUT_MS),
    headers: {
      Authorization: 'Bearer ' + apiKey,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const body = await res.text();
    const err = new Error('Groq returned ' + res.status + ': ' + body.slice(0, 200));
    err.status = res.status;
    err.body = body;
    throw err;
  }
  return parseCompletion(await res.json());
}

function sanitizeLabel(value) {
  return String(value == null ? '' : value)
    .toUpperCase()
    .replace(/[^A-Z0-9 ]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 12)
    .trim();
}

// Up to 3 strings trimmed to 28 chars; the field is omitted unless all 3 are valid.
function sanitizeCaptions(value) {
  if (!Array.isArray(value)) return undefined;
  const out = [];
  for (const c of value) {
    if (typeof c !== 'string') continue;
    const t = c.trim();
    if (!t) continue;
    out.push(t.slice(0, 28).trimEnd());
    if (out.length >= 3) break;
  }
  return out.length === 3 ? out : undefined;
}

function sanitizeUrgency(value) {
  const n = typeof value === 'number' ? value
    : (typeof value === 'string' && value.trim() !== '' ? Number(value) : NaN);
  return Number.isFinite(n) ? Math.min(1, Math.max(0, n)) : 0.15;
}

// Returns [globalIndex, entry] or null when the item must be dropped.
// Indices are global across the whole headline list (see the user prompt).
function validateItem(item, total) {
  if (!item || typeof item !== 'object') return null;
  const rawIndex = item.i !== undefined ? item.i : item.index;
  const idx = typeof rawIndex === 'string' && rawIndex.trim() !== '' ? Number(rawIndex) : rawIndex;
  if (!Number.isInteger(idx) || idx < 0 || idx >= total) return null;
  const slot = (v, allowed) => (typeof v === 'string' && allowed.has(v.trim().toLowerCase()) ? v.trim().toLowerCase() : null);
  const actor = slot(item.actor, ACTORS);
  const setting = slot(item.setting, SETTINGS);
  const action = slot(item.action, ACTIONS);
  if (!actor || !setting || !action) return null;
  const entry = { actor, setting, action, urgency: sanitizeUrgency(item.urgency), label: sanitizeLabel(item.label) };
  const captions = sanitizeCaptions(item.captions);
  if (captions) entry.captions = captions;
  return [idx, entry];
}

async function main() {
  const { once, file } = parseArgs(process.argv.slice(2));
  let html;
  try {
    html = fs.readFileSync(file, 'utf8');
  } catch (err) {
    console.error('enrich: cannot read ' + file + ': ' + err.message);
    process.exit(1);
  }

  let headlines;
  try {
    headlines = extractHeadlines(html);
  } catch (err) {
    console.error('enrich: ' + err.message + ' in ' + path.basename(file));
    process.exit(1);
  }
  if (headlines.length === 0) {
    console.warn('enrichment skipped: no headlines in ' + path.basename(file));
    return;
  }

  const markerStart = html.indexOf(MARKER_START);
  const markerEnd = html.indexOf(MARKER_END);
  if (markerStart < 0 || markerEnd < 0 || markerEnd < markerStart) {
    console.error('enrich: HEADLINES_DATA markers (' + MARKER_START + ' ... ' + MARKER_END + ') not found in ' + path.basename(file));
    if (once) process.exit(1); // an integration bug must be loud in the deploy
    return;
  }

  const fixturePath = process.env.GROQ_FIXTURE || null;
  const apiKey = process.env.GROQ_API_KEY || '';
  if (!fixturePath && !apiKey) {
    console.warn('enrichment skipped (no GROQ_API_KEY)');
    return;
  }

  let fixture = null;
  if (fixturePath) {
    try {
      fixture = parseCompletion(JSON.parse(fs.readFileSync(path.resolve(fixturePath), 'utf8')));
    } catch (err) {
      console.error('enrich: cannot use GROQ_FIXTURE ' + fixturePath + ': ' + err.message);
      process.exit(1);
    }
  }
  // GROQ_MODEL set -> exactly that model. Unset -> gpt-oss-20b first, with
  // a single retry on gpt-oss-120b only when the first is 404/model_not_found
  // (llama-3.1-8b-instant was retired for free/developer tiers 2026-08-16).
  const models = process.env.GROQ_MODEL
    ? [process.env.GROQ_MODEL]
    : ['openai/gpt-oss-20b', 'openai/gpt-oss-120b'];

  const data = {};
  let batchesOk = 0, apiCalls = 0;
  const totalBatches = Math.ceil(headlines.length / BATCH_SIZE);
  for (let start = 0, batchNo = 0; start < headlines.length; start += BATCH_SIZE, batchNo++) {
    const batch = headlines.slice(start, start + BATCH_SIZE).map((headline, j) => ({ i: start + j, headline }));
    try {
      apiCalls++;
      let parsed;
      if (fixture) {
        parsed = fixture;
      } else {
        try {
          parsed = await callGroq(apiKey, models[0], batch);
        } catch (err) {
          if (models.length > 1 && isModelNotFound(err)) {
            console.warn('enrich: model ' + models[0] + ' not found (404/model_not_found); retrying batch ' + (batchNo + 1) + ' with ' + models[1]);
            apiCalls++;
            parsed = await callGroq(apiKey, models[1], batch);
          } else {
            throw err;
          }
        }
      }
      if (!Array.isArray(parsed.items)) throw new Error('model response items is not an array');
      batchesOk++;
      for (const item of parsed.items) {
        const valid = validateItem(item, headlines.length);
        if (!valid) {
          console.warn('enrich: dropping invalid item in batch ' + (batchNo + 1) + ': ' + JSON.stringify(item).slice(0, 120));
          continue;
        }
        data[headlines[valid[0]]] = valid[1];
      }
    } catch (err) {
      console.warn('enrich: batch ' + (batchNo + 1) + ' failed (' + err.message + '); omitting its entries');
    }
  }

  const json = JSON.stringify(data).replace(/</g, '\\u003c');
  const block = MARKER_START + '\nconst HEADLINES_DATA = ' + json + ';\n' + MARKER_END;
  fs.writeFileSync(file, html.slice(0, markerStart) + block + html.slice(markerEnd + MARKER_END.length));
  console.log('enrich: done - batches ok ' + batchesOk + '/' + totalBatches +
    ', api calls ' + apiCalls + (fixturePath ? ' (fixture)' : '') +
    ', enriched ' + Object.keys(data).length + '/' + headlines.length +
    ' headlines in ' + path.basename(file));
}

main();
