// Open the page in live mode through the SSH tunnel and print its log/live status periodically.
// needs playwright-core + chromium-headless-shell (npx playwright-core install chromium-headless-shell)
import { chromium } from 'playwright-core';
const url = process.argv[2], secs = Number(process.argv[3] || 60);
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const pg = await b.newPage({ viewport: { width: 1500, height: 900 } });
pg.on('pageerror', (e) => console.log('PAGEERROR', e.message));
pg.on('console', (m) => { if (m.type() === 'error') console.log('CONSOLE', m.text()); });
await pg.goto(url);
await pg.waitForFunction(() => document.querySelector('#log')?.textContent.length > 0, null, { timeout: 180000 });
console.log('READY isolated=', await pg.evaluate(() => crossOriginIsolated));
const t0 = Date.now(); let seen = 0, k = 0;
while (Date.now() - t0 < secs * 1000) {
  await pg.waitForTimeout(2000);
  const lines = await pg.$$eval('#log div', (d) => d.map((x) => x.textContent));
  for (const l of lines.slice(seen)) console.log('LOG', l);
  seen = lines.length;
  if (++k % 5 === 0) console.log('LIVE', (await pg.textContent('#livestat'))?.replace(/\s+/g, ' ').slice(0, 300));
}
await pg.screenshot({ path: 'live_e2e.png' });
await b.close();
