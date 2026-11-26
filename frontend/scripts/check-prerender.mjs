// Checks a PRODUCTION build (`npm run build` first):  npm run check:prerender
//
// 1. The prerendered home page is the honest loading state: it claims no
//    settled data mode and shows no figures computed by nobody. Built with no
//    engine API (the hosted demo) it says it is loading a recording and never
//    that it is connecting to an engine it does not have. It does carry the
//    hero's question, and none of the answer that only a result can give.
// 2. Built without NEXT_PUBLIC_API_URL / NEXT_PUBLIC_SITE_URL, nothing the
//    browser receives points at localhost (the visitor's own machine): not
//    the prerendered HTML (metadata / Open Graph links) and not the client JS.
//    With those variables set, the check confirms they were baked in instead.
// 3. og:url is the site's own URL when NEXT_PUBLIC_SITE_URL is set, and absent
//    when it is not: a shared link must name this page, not the repository.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";

const root = new URL("..", import.meta.url).pathname;
const html = readFileSync(join(root, ".next/server/app/index.html"), "utf8");
// The page's words as a reader gets them: React escapes ' " & < > in the HTML.
const text = html
  .replaceAll("&#x27;", "'")
  .replaceAll("&quot;", '"')
  .replaceAll("&lt;", "<")
  .replaceAll("&gt;", ">")
  .replaceAll("&amp;", "&");
const failures = [];
const apiUrl = process.env.NEXT_PUBLIC_API_URL;
const siteUrl = process.env.NEXT_PUBLIC_SITE_URL;

const CONNECTING = "Connecting to the AlphaForge engine";
const LOADING = apiUrl ? CONNECTING : "Loading the engine's recorded output";
if (!text.includes(LOADING)) failures.push(`prerendered page is not the loading state ("${LOADING}")`);
if (!apiUrl && text.includes(CONNECTING)) failures.push("a build with no engine API claims to be connecting to one");
for (const claim of ["Live engine", "Recorded snapshot", "Engine offline", "Not recorded", "Request rejected", "Demo data"]) {
  if (text.includes(claim)) failures.push(`prerendered page claims "${claim}"`);
}
// The hero's question is the page's own and ships in the HTML; its answer, the
// particulars under it and the recording's note exist only once a result does.
if (!text.includes("Would this trading idea have beaten just holding?")) failures.push("prerendered page lacks the hero question");
for (const [marker, what] of [
  ['data-testid="answer"', "an answer"],
  ['data-testid="result-detail"', "a result's particulars"],
  ["How this demo works", "the recording's note"],
  ["It finished", "an answer"],
]) {
  if ((marker.startsWith("data-") ? html : text).includes(marker)) failures.push(`prerendered page already shows ${what} (${marker})`);
}

function files(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? files(path) : [path];
  });
}
const chunks = files(join(root, ".next/static")).filter((f) => f.endsWith(".js"));
// A localhost URL (not the bare word: Next's URL polyfill compares hosts to
// "localhost", which is harmless).
const LOCALHOST_URL = /https?:\/\/localhost[:/]/;
if (!siteUrl && LOCALHOST_URL.test(html)) failures.push("prerendered HTML links to localhost");
// og:url is the shared page's own address: this site, never the source repository.
const ogUrl = html.match(/<meta property="og:url" content="([^"]*)"/)?.[1];
const bare = (url) => url?.trim().replace(/\/+$/, "");
if (siteUrl) {
  if (bare(ogUrl) !== bare(siteUrl)) failures.push(`og:url is ${ogUrl ?? "missing"}, not ${siteUrl}`);
} else if (ogUrl !== undefined) {
  failures.push(`og:url is ${ogUrl} on a build with no NEXT_PUBLIC_SITE_URL`);
}
if (!apiUrl) {
  const leaking = chunks.filter((f) => LOCALHOST_URL.test(readFileSync(f, "utf8")));
  if (leaking.length) failures.push(`client JS calls localhost: ${leaking.map((f) => f.slice(root.length)).join(", ")}`);
} else if (!chunks.some((f) => readFileSync(f, "utf8").includes(apiUrl.replace(/\/+$/, "")))) {
  failures.push(`NEXT_PUBLIC_API_URL=${apiUrl} is not in the client bundle -- was it set at BUILD time?`);
}

if (failures.length) {
  console.error("check-prerender FAILED:\n  - " + failures.join("\n  - "));
  process.exit(1);
}
console.log(`check-prerender OK (${chunks.length} client chunks; API URL ${apiUrl ? "baked in" : "unset -> no network calls"})`);
