// Run with Node 18 or newer:  node update-news.js
// On your computer: keep it next to ascii-news-animator.html (local daemon mode).
// On GitHub: keep it next to index.html and run with --once (the 6-hourly
// Actions workflow does this and deploys the refreshed list to Pages).
// The browser also fetches these feeds live every 10 minutes; this script
// maintains the built-in fallback list baked into index.html.
const fs = require('fs');
const path = require('path');
const ONCE = process.argv.includes('--once');
const FILE = path.join(__dirname, ONCE ? 'index.html' : 'ascii-news-animator.html');
const TIMEOUT_MS = 15000;
const MAX_NEWS = 60;

// Keep FEEDS in sync with the FEEDS list in index.html.
const FEEDS = [
  { label: 'BBC World', url: 'https://feeds.bbci.co.uk/news/world/rss.xml', cap: 30 },
  { label: 'BBC Top Stories', url: 'https://feeds.bbci.co.uk/news/rss.xml', cap: 15 },
  { label: 'BBC Technology', url: 'https://feeds.bbci.co.uk/news/technology/rss.xml', cap: 10 },
  { label: 'BBC Science', url: 'https://feeds.bbci.co.uk/news/science_and_environment/rss.xml', cap: 10 },
  { label: 'BBC Business', url: 'https://feeds.bbci.co.uk/news/business/rss.xml', cap: 10 },
  { label: 'BBC Entertainment', url: 'https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml', cap: 10 },
  { label: 'Guardian World', url: 'https://www.theguardian.com/world/rss', cap: 15 },
  { label: 'Guardian Film', url: 'https://www.theguardian.com/film/rss', cap: 10 },
  { label: 'Guardian Music', url: 'https://www.theguardian.com/music/rss', cap: 10 },
];

const decode = s => s.replace(/<!\[CDATA\[|\]\]>/g, '')
  .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(+n))
  .replace(/&#x([0-9a-f]+);/gi, (_, n) => String.fromCodePoint(parseInt(n, 16)))
  .replace(/&quot;/g, '"').replace(/&apos;/g, "'")
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').trim();

async function fetchFeed(feed) {
  const res = await fetch(feed.url, {
    signal: AbortSignal.timeout(TIMEOUT_MS),
    headers: {
      'User-Agent': 'ascii-news-animator/1.0 (multi-feed headline updater)',
      Accept: 'application/rss+xml, application/xml, text/xml',
    },
  });
  if (!res.ok) throw new Error(feed.label + ' returned ' + res.status);
  const xml = await res.text();
  const items = xml.match(/<item>[\s\S]*?<\/item>/g) || [];
  const seen = new Set();
  const titles = [];
  for (const item of items) {
    const m = item.match(/<title>([\s\S]*?)<\/title>/);
    if (!m) continue;
    const title = decode(m[1]);
    if (title.length < 10 || seen.has(title)) continue;
    seen.add(title);
    titles.push(title);
    if (titles.length >= feed.cap) break;
  }
  return titles;
}

// Round-robin merge across feeds, deduped by normalized title.
function mergeTitles(lists, capTotal) {
  const seen = new Set(), out = [];
  const key = s => s.toLowerCase().replace(/[^a-z0-9]/g, '');
  let idx = 0, added = true;
  while (out.length < capTotal && added) {
    added = false;
    for (const list of lists) {
      if (idx < list.length) {
        added = true;
        const k = key(list[idx]);
        if (!seen.has(k)) { seen.add(k); out.push(list[idx]); if (out.length >= capTotal) break; }
      }
    }
    idx++;
  }
  return out;
}

async function update() {
  try {
    const results = await Promise.allSettled(FEEDS.map(fetchFeed));
    const lists = [];
    results.forEach((r, i) => {
      if (r.status === 'fulfilled' && r.value.length >= 3) lists.push(r.value);
      else console.error('feed failed:', FEEDS[i].label, r.status === 'rejected' ? r.reason.message : 'too few headlines');
    });
    const titles = mergeTitles(lists, MAX_NEWS);
    // Fail loud instead of publishing a nearly-empty list: the old list stays up.
    if (titles.length < 5) throw new Error('Only ' + titles.length + ' usable headlines across all feeds');

    const list = 'const news=' + JSON.stringify(titles).replace(/</g, '\\u003c') + ';';
    let replaced = false;
    const html = fs.readFileSync(FILE, 'utf8')
      .replace(/const news=\[[\s\S]*?\];(?=\r?\n)/, () => { replaced = true; return list; });
    if (!replaced) throw new Error('Headline list pattern not found in ' + path.basename(FILE));

    fs.writeFileSync(FILE, html);
    console.log(new Date().toLocaleString(), 'updated', titles.length, 'headlines from', lists.length, 'feeds in', path.basename(FILE));
  } catch (err) {
    console.error(new Date().toLocaleString(), 'kept the old list:', err.message);
    if (ONCE) process.exitCode = 1; // stops the deploy, so the last good site stays up
  }
}

update();
if (!ONCE) setInterval(update, 6 * 60 * 60 * 1000);
