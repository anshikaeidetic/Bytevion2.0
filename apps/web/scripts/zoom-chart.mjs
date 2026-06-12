// One-off close-up of the dashboard movement panel, light + dark.
import { chromium } from "playwright";

const base = "http://localhost:3000";
const out = "../../.runtime/visual/";

const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1540, height: 940 }, deviceScaleFactor: 2 });
const page = await context.newPage();

await page.goto(`${base}/login`, { waitUntil: "domcontentloaded" });
await page.fill('input[type="email"]', "byte@bytevion.dev");
await page.fill('input[type="password"]', "VisualCheck#2026");
await page.click('button[type="submit"]');
await page.waitForURL("**/dashboard**", { timeout: 20000 });

for (const theme of ["light", "dark"]) {
  await page.evaluate((mode) => localStorage.setItem("byte-theme", mode), theme);
  await page.goto(`${base}/dashboard`, { waitUntil: "domcontentloaded" });
  await page.waitForSelector("#main-content", { timeout: 20000 });
  await page.waitForTimeout(2600);
  const panel = page.locator("section", { hasText: "Thirty-day movement" }).first();
  await panel.screenshot({ path: `${out}chart-panel-${theme}.png` });
  console.log(`captured chart-panel-${theme}.png`);
}

await browser.close();
