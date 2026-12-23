// Run with Node 18 or newer:  node update-news.js
// On your computer: keep it next to ascii-news-animator.html.
// On GitHub: keep it next to index.html and run with --once.
const fs = require('fs');
const path = require('path');
const ONCE = process.argv.includes('--once');
const FILE = path.join(__dirname, ONCE ? 'index.html' : 'ascii-news-animator.html');
const FEED = 'https://feeds.bbci.co.uk/news/world/rss.xml';
const TIMEOUT_MS = 15000;

const decode = s => s.replace(/<!\[CDATA\[|\]\]>/g, '')
  .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(+n))
  .replace(/&#x([0-9a-f]+);/gi, (_, n) => String.fromCodePoint(parseInt(n, 16)))
  .replace(/&quot;/g, '"').replace(/&apos;/g, "'")
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').trim();

async function fetchFeed() {
  const res = await fetch(FEED, {
    signal: AbortSignal.timeout(TIMEOUT_MS),
    headers: {
      'User-Agent': 'ascii-news-animator/1.0 (BBC World headline updater)',
      Accept: 'application/rss+xml, application/xml, text/xml',
    },
  });
  if (!res.ok) throw new Error('Feed returned ' + res.status);
  return res.text();
}

async function update() {
  try {
    const xml = await fetchFeed();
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
      if (titles.length >= 20) break;
    }
    // Fail loud instead of publishing a nearly-empty list: the old list stays up.
    if (titles.length < 5) throw new Error('Only ' + titles.length + ' usable headlines in feed');

    const list = 'const news=' + JSON.stringify(titles).replace(/</g, '\\u003c') + ';';
    let replaced = false;
    let html = fs.readFileSync(FILE, 'utf8')
      .replace(/const news=\[[\s\S]*?\];(?=\r?\n)/, () => { replaced = true; return list; });
    if (!replaced) throw new Error('Headline list pattern not found in ' + path.basename(FILE));

    // An open page reloads itself every 30 minutes to pick up the new list
    if (!html.includes('location.reload')) {
      html = html.replace('</body>', () => '<script>setTimeout(()=>location.reload(),18e5)<\/script></body>');
    }
    fs.writeFileSync(FILE, html);
    console.log(new Date().toLocaleString(), 'updated', titles.length, 'headlines in', path.basename(FILE));
  } catch (err) {
    console.error(new Date().toLocaleString(), 'kept the old list:', err.message);
    if (ONCE) process.exitCode = 1; // stops the deploy, so the last good site stays up
  }
}

update();
if (!ONCE) setInterval(update, 6 * 60 * 60 * 1000);
