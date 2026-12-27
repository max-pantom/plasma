// @ts-check
"use strict";
const { readFile } = require("node:fs/promises");

/** @param {string} path */
async function loadConfig(path) {
  const raw = await readFile(path, "utf8");
  const cfg = JSON.parse(raw);
  return { retries: 3, timeoutMs: 1500, ...cfg };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function withRetry(fn, { retries = 3, backoff = 100 } = {}) {
  let lastErr;
  for (let i = 0; i <= retries; i++) {
    try { return await fn(i); } catch (err) { lastErr = err; await sleep(backoff * 2 ** i); }
  }
  throw lastErr ?? new Error(`failed after ${retries} retries`);
}

module.exports = { loadConfig, withRetry };
