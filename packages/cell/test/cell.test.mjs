// Run: node --test packages/cell/test   (after scripts/build-packages.sh)
// Checks Cell against token ids produced by Hugging Face `tokenizers` 1.0.1 (see reference-ids.json).
// CELL_MODULE=@primitive8/cell runs the same tests against an installed copy; CELL_NETWORK=0 skips the downloads.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";

const here = new URL(".", import.meta.url);
const { Cell } = await import(process.env.CELL_MODULE ?? new URL("../dist/index.js", here).href);
const reference = JSON.parse(readFileSync(new URL("reference-ids.json", here), "utf8"));
const network = process.env.CELL_NETWORK !== "0";

// cl100k and o200k are tiktoken files, checked against `tiktoken` 0.14.0; gpt2 and qwen2.5 against `tokenizers` 1.0.1.
for (const name of ["gpt2", "qwen2.5", "cl100k", "o200k"]) {
  test(`${name}: encode and decode match the reference ids`, { skip: !network && "CELL_NETWORK=0" }, async () => {
    const tok = await Cell.load(name);
    for (const [text, ids] of reference[name]) {
      const got = tok.encode(text, { special: "allow" });
      assert.ok(got instanceof Uint32Array);
      assert.deepEqual(Array.from(got), ids, `encode ${JSON.stringify(text)}`);
      assert.equal(tok.count(text, { special: "allow" }), ids.length);
      if (!text.includes("<|")) assert.equal(tok.decode(got), text, `round trip ${JSON.stringify(text)}`);
    }
    tok.free();
  });
}

test("known ids: Qwen 2.5 and GPT-2 on 'Hello, world!'", { skip: !network && "CELL_NETWORK=0" }, async () => {
  const qwen = await Cell.load("qwen2.5");
  assert.deepEqual(Array.from(qwen.encode("Hello, world!")), [9707, 11, 1879, 0]);
  const gpt2 = await Cell.load("gpt2");
  assert.deepEqual(Array.from(gpt2.encode("Hello, world!")), [15496, 11, 995, 0]);
  qwen.free(); gpt2.free();
});

test("bytes, a Response and a URL give the same ids; special options", { skip: !network && "CELL_NETWORK=0" }, async () => {
  const url = "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json";
  const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
  assert.equal(createHash("sha256").update(bytes).digest("hex"), Cell.vocabularies().find((v) => v.id === "gpt2").sha256);
  const a = await Cell.load(bytes);
  const b = await Cell.load(await fetch(url));
  const c = await Cell.load(url);
  const text = "Plasma <|endoftext|> Cell";
  assert.deepEqual(a.encode(text), b.encode(text));
  assert.deepEqual(a.encode(text), c.encode(text));
  assert.ok(a.encode(text).includes(50256));
  assert.ok(!a.encode(text, { special: "text" }).includes(50256));
  assert.throws(() => a.encode("<|endoftext|>", { special: "deny" }));
  // The options of one call do not leak into the next.
  assert.ok(a.encode(text).includes(50256));
  a.free(); b.free(); c.free();
});

test("a local file path works in Node", { skip: !network && "CELL_NETWORK=0" }, async () => {
  const { writeFileSync, mkdtempSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const bytes = new Uint8Array(await (await fetch("https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json")).arrayBuffer());
  const file = join(mkdtempSync(join(tmpdir(), "cell-")), "gpt2.tokenizer.json");
  writeFileSync(file, bytes);
  const tok = await Cell.load(file);
  assert.deepEqual(Array.from(tok.encode("Hello, world!")), [15496, 11, 995, 0]);
  tok.free();
});

test("errors say what to do", async () => {
  await assert.rejects(Cell.load("llama3"), /unknown vocabulary "llama3".*gpt2, qwen2.5/);
  await assert.rejects(Cell.load(new Uint8Array([1, 2, 3])), /pass \{ name \}/);
  await assert.rejects(Cell.load(42), /needs a vocabulary name/);
});

test("decode rejects bad ids and a freed tokenizer", { skip: !network && "CELL_NETWORK=0" }, async () => {
  const tok = await Cell.load("gpt2");
  assert.throws(() => tok.decode([-1]), RangeError);
  assert.throws(() => tok.decode([1.5]), RangeError);
  tok.free();
  assert.throws(() => tok.encode("x"), /freed/);
});
