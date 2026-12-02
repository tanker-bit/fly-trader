// Log in to the Investopedia simulator ONCE by hand and save the browser session (cookies + the token request) to session_state.json.
// Put this file in the library folder (next to package.json) and run it from there:   node login_once.mjs
// A real browser window opens. Log in yourself (email, then the emailed code). When the site hands out its access token, this script saves
// session_state.json and closes the window. Nothing is typed for you and no password is stored.
// session_state.json lets anyone act as you in the game: keep it in the library folder, never commit it, never send it to anyone.
// It prints only NAMES and dates (cookie names, header names, token field names), never values, so its output is safe to paste back.
import puppeteer from "puppeteer";
import fs from "fs";

const TOKEN_URL = "https://www.investopedia.com/simulator/api/auth/token";
let state = null;
let lastReq = null;

const browser = await puppeteer.launch({ headless: false, defaultViewport: null });
const page = await browser.newPage();

page.on("request", (req) => { if (req.url().split("?")[0] === TOKEN_URL) lastReq = req; });

page.on("response", async (response) => {
  if (state || response.url().split("?")[0] !== TOKEN_URL) return;
  let data = null;
  try { data = JSON.parse(await response.text()); } catch (e) { return; }
  if (!data || !data.accessToken) { console.log("token address answered " + response.status() + " without a token (probably not logged in yet)"); return; }
  const req = lastReq || response.request();
  const headers = { ...req.headers() };
  delete headers["cookie"]; delete headers["authorization"];
  const cdp = await page.createCDPSession();
  const cookies = (await cdp.send("Network.getAllCookies")).cookies;          // every cookie of this temporary browser, whatever its path
  let bodyKeys = null;
  const post = req.postData();
  if (post) { try { bodyKeys = Object.keys(JSON.parse(post)); } catch (e) { bodyKeys = "(not json, " + post.length + " characters)"; } }
  state = { saved_at: new Date().toISOString(), token_response: data, request: { method: req.method(), url: req.url(), headers, post_data: post || null }, cookies };
  fs.writeFileSync("./session_state.json", JSON.stringify(state, null, 1));
  console.log("login captured: session_state.json saved");
  console.log("token reply fields: " + Object.keys(data).join(",") + "   expiresIn: " + data.expiresIn);
  console.log("token request: " + req.method() + " " + req.url() + "   header names: " + Object.keys(headers).join(",") + "   body fields: " + JSON.stringify(bodyKeys));
  console.log("cookies saved, without the advertising and analytics ones (name, domain, path, expires, httpOnly):");
  const noise = /^(_ga|__gads|__gpi|__eoi|_gcl|cto_|panorama|_pn_|_cc_|_pubcid|_lr_|cw-test|OptanonConsent|__cf_bm|AWSALB)/;
  for (const c of cookies.filter((c) => !noise.test(c.name))) console.log("   " + c.name + "  " + c.domain + "  " + c.path + "  " + (c.expires > 0 ? new Date(c.expires * 1000).toISOString() : "session") + "  httpOnly=" + c.httpOnly);
  console.log("total cookies saved: " + cookies.length);
  // can these cookies alone (no browser) fetch a token?
  const u = new URL(TOKEN_URL);
  const use = cookies.filter((c) => (c.domain.startsWith(".") ? u.hostname.endsWith(c.domain.slice(1)) : u.hostname === c.domain) && u.pathname.startsWith(c.path));
  try {
    const r = await fetch(TOKEN_URL, { method: "POST", headers: { cookie: use.map((c) => c.name + "=" + c.value).join("; "), "user-agent": headers["user-agent"] || "Mozilla/5.0", referer: headers["referer"] || "https://www.investopedia.com/simulator" } });
    let j = null; try { j = await r.json(); } catch (e) {}
    console.log("replay of the token request outside the browser with " + use.length + " cookies: status " + r.status + ", reply fields: " + (j ? Object.keys(j).join(",") : "none"));
  } catch (e) { console.log("replay failed: " + e.message); }
});

await page.goto("https://www.investopedia.com/simulator", { waitUntil: "load", timeout: 60000 });
console.log("A browser window opened. Click LOG IN, enter your email and the code you get by email. Waiting up to 10 minutes ...");
const t0 = Date.now();
while (!state && Date.now() - t0 < 10 * 60 * 1000) await new Promise((r) => setTimeout(r, 1000));
await new Promise((r) => setTimeout(r, 2000));
await browser.close();
console.log(state ? "done" : "timed out: nothing was saved");
process.exit(state ? 0 : 1);
