import { chromium } from "playwright-core";
import fs from "node:fs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const FRAME_DIR = process.env.FRAME_DIR || "/tmp/agent-lab-record/frames";
fs.rmSync(FRAME_DIR, { recursive: true, force: true });
fs.mkdirSync(FRAME_DIR, { recursive: true });
let frameNo = 0;

const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--disable-gpu", "--force-device-scale-factor=1"] });
const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
const page = await context.newPage();

// 帧抓取：每 400ms 截一张（由独立循环驱动，保证时间连续性）
let capture = true;
(async () => {
  while (capture) {
    try {
      const p = `${FRAME_DIR}/f_${String(frameNo++).padStart(5, "0")}.jpg`;
      await page.screenshot({ path: p, type: "jpeg", quality: 82 });
    } catch {}
    await sleep(400);
  }
})();

await page.goto(process.env.APP_URL || "http://127.0.0.1:4173/", { waitUntil: "networkidle" });
await sleep(2200);

const composer = page.locator("textarea").first();
const scrollText = async () => (await page.locator(".chat-scroll").innerText().catch(() => "")) || "";

async function send(text, waitText, timeout = 25000) {
  await composer.click();
  await composer.fill(text);
  await sleep(800);
  await composer.press("Enter");
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    await sleep(250);
    if (waitText) {
      const body = await scrollText();
      if (body.includes(waitText)) return true;
    }
  }
  return false;
}

// 1) P0171 工具路由 + RAG
console.log("q1:", await send("P0171 是什么故障，常见原因有哪些？", "已完成操作"));
await sleep(2500);

// 2) 清码 -> interrupt 确认卡 -> 取消
console.log("q2:", await send("帮我清除故障码", "需要确认"));
await sleep(2200);
const rejectBtn = page.getByRole("button", { name: "取消" }).last();
if (await rejectBtn.count()) { await rejectBtn.click().catch(() => {}); await sleep(2000); }

// 3) 再次清码 -> 确认执行（resume）
console.log("q3:", await send("清除故障码", "需要确认"));
await sleep(1800);
const okBtn = page.getByRole("button", { name: "确认执行" }).last();
if (await okBtn.count()) { await okBtn.click().catch(() => {}); await sleep(2600); }

// 4) 数据流工具
console.log("q4:", await send("读取当前数据流", "数据流"));
await sleep(2600);

// 5) 在线评测
await page.getByRole("button", { name: /运行 RAG 评测/ }).click().catch(() => {});
for (let i = 0; i < 60; i++) {
  await sleep(400);
  if (await page.locator(".eval-table").first().count()) break;
}
await sleep(5000);

capture = false;
await sleep(700);
await context.close();
await browser.close();
console.log("frames:", frameNo);
