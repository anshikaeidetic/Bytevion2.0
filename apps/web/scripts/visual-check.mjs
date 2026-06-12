// Dual-mode visual walk: sign in once, capture every portal route in light and
// dark, full page, to .runtime/visual/. Pixel review happens on the captures.
//
//   node scripts/visual-check.mjs [baseURL] [email] [password]

import { mkdirSync } from "node:fs";
import { chromium } from "playwright";

const base = process.argv[2] ?? "http://localhost:3000";
const email = process.argv[3] ?? "byte@bytevion.dev";
const password = process.argv[4] ?? "VisualCheck#2026";
const outDir = new URL("../../../.runtime/visual/", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");

const ROUTES = [
  "/dashboard",
  "/setup",
  "/onboarding",
  "/models",
  "/keys",
  "/chat",
  "/compare",
  "/requests",
  "/operations",
  "/mcp",
  "/settings",
];

mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1540, height: 940 }, deviceScaleFactor: 1 });
const page = await context.newPage();

page.on("pageerror", (error) => console.log(`pageerror: ${error.message}`));

await page.goto(`${base}/login`, { waitUntil: "networkidle" });
await page.fill('input[type="email"]', email);
await page.fill('input[type="password"]', password);
await page.click('button[type="submit"]');
await page.waitForURL("**/dashboard**", { timeout: 20000 });

for (const theme of ["light", "dark"]) {
  await page.evaluate((mode) => localStorage.setItem("byte-theme", mode), theme);
  for (const route of ROUTES) {
    // Some views poll live endpoints, so networkidle never settles. Each full
    // load re-resolves the session; the authenticated shell mounts #main-content,
    // so waiting on it (plus a render pause) is what a stable capture needs.
    await page.goto(`${base}${route}`, { waitUntil: "domcontentloaded" });
    await page.waitForSelector("#main-content", { timeout: 20000 });
    await page.waitForTimeout(2400);
    const name = `${route.slice(1)}-${theme}.png`;
    await page.screenshot({ path: `${outDir}${name}`, fullPage: true });
    console.log(`captured ${name}`);
  }
}

await browser.close();
