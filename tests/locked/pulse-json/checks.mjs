// The schema matcher and the AI SDK mapping, with no GPU. node checks.mjs RESULTS
// The matcher is dist/engine/pulse-wasm/js/json.js: jsonMatcher(schema) gives
//   { push(bytes): boolean   takes the bytes, or refuses and changes nothing
//     complete: boolean      the text so far is a whole value that matches
//     closed: boolean }      and nothing more may follow
// It throws an Error named "PulseSchemaError" naming the keyword and path of anything it cannot enforce.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import Ajv from "ajv";
import { Output, generateText, jsonSchema, streamText } from "ai";
import { dev } from "./dev.mjs";
import { heldback } from "./heldback.mjs";
import { coverage, refused } from "./coverage.mjs";

globalThis.AI_SDK_LOG_WARNINGS = false;
const [results] = process.argv.slice(2);
const report = (name, ok, detail = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${ok ? "" : `: ${String(detail).split("\n")[0].slice(0, 220)}`}`);
  fs.appendFileSync(results, JSON.stringify({ name, ok: !!ok }) + "\n");
};
async function check(name, body) {
  try { await body(); report(name, true); } catch (error) { report(name, false, error?.message ?? error); }
}
const assert = (ok, what) => { if (!ok) throw new Error(what); };

let jsonMatcher, pulse, loadError;
try {
  ({ jsonMatcher } = await import(pathToFileURL(path.resolve("node_modules/@primitive8/pulse/dist/engine/pulse-wasm/js/json.js")).href));
} catch (error) { loadError = error; }
try { ({ pulse } = await import("@primitive8/pulse/ai-sdk")); } catch (error) { loadError ??= error; }
const matcher = (schema) => { if (!jsonMatcher) throw loadError; return jsonMatcher(structuredClone(schema)); };

const ajv = new Ajv({ strict: false, allowUnionTypes: true, validateSchema: false });
const validator = (schema) => ajv.compile(structuredClone({ ...schema, $schema: undefined, $id: undefined }));
const encoder = new TextEncoder(), decoder = new TextDecoder("utf-8", { fatal: true });

function random(seed) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// ---- fuzz: random choices among what the matcher accepts must always end in a valid value ---------------------------

function namesAndLiterals(schema, out = new Set()) {
  if (!schema || typeof schema !== "object") return out;
  for (const [key, value] of Object.entries(schema)) {
    if (key === "properties") for (const name of Object.keys(value)) out.add(JSON.stringify(name) + ":");
    if (key === "enum") for (const v of value) out.add(JSON.stringify(v));
    if (key === "const") out.add(JSON.stringify(value));
    namesAndLiterals(value, out);
  }
  return out;
}
const SINGLE = Array.from({ length: 256 }, (_, i) => Uint8Array.of(i));
const CHUNKS = ['"', '{"', '":', '":"', '",', '},{', '[{', "}]", "true", "false", "null", "12", "-3.5", "e+", " ", "\\n", "\\u0041", "\\ud800", "é", "€", "😀", "{}", "[]", "0.", "hello world"].map((s) => encoder.encode(s));
// When a run is long enough it leans towards finishing: closers first, then values, then whatever is left.
const CLOSING = ['"', "]", "}", ",", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "-", ":", "t", "r", "u", "e", "f", "a", "l", "s", "n", "{", "["].map((s) => encoder.encode(s));

function walk(schema, seed, extra) {
  const rand = random(seed), m = matcher(schema), chosen = [];
  const pool = [...SINGLE.slice(32, 127), ...CHUNKS, ...extra];
  const budget = 4 + Math.floor(rand() * 60);
  let length = 0;
  for (let step = 0; step < 4000; step++) {
    if (m.closed || (m.complete && (length >= budget || rand() < 0.08))) break;
    let next = null;
    const attempt = (chunk) => (m.push(chunk) ? (next = chunk, true) : false);
    if (length < budget) {
      for (let i = 0; i < 40 && !next; i++) {
        const r = rand();
        attempt(r < 0.15 && extra.length ? extra[Math.floor(rand() * extra.length)] : r < 0.4 ? CHUNKS[Math.floor(rand() * CHUNKS.length)] : pool[Math.floor(rand() * pool.length)]);
      }
    } else next = CLOSING.find((chunk) => attempt(chunk)) ?? null;
    if (!next) for (const chunk of [...SINGLE, ...extra]) if (attempt(chunk)) break;
    if (!next) { assert(m.complete, `dead end after ${JSON.stringify(Buffer.concat(chosen).toString())}`); break; }
    chosen.push(next);
    length += next.length;
    assert(step < 3999, "did not finish");
  }
  const text = decoder.decode(Buffer.concat(chosen));
  assert(m.complete, `not complete: ${text}`);
  return { text, value: JSON.parse(text) };
}

function fuzz(schemas, runs, seed) {
  let done = 0, distinct = new Set();
  const failures = [];
  schemas.forEach((schema, i) => {
    const count = Math.ceil((runs - done) / (schemas.length - i));
    const extra = [...namesAndLiterals(schema)].map((s) => encoder.encode(s));
    let validate;
    for (let n = 0; n < count; n++, done++) {
      try {
        validate ??= validator(schema);
        const { text, value } = walk(schema, seed + i * 100_003 + n, extra);
        distinct.add(`${i}:${text}`);
        assert(validate(value), `invalid: ${text} ${ajv.errorsText(validate.errors)}`);
      } catch (error) { failures.push(`schema ${i}: ${error.message}`); }
    }
  });
  // A matcher that only ever allows one answer per schema would pass the validator: ask for variety too.
  assert(!failures.length, `${failures.length} of ${done} runs failed, first: ${failures[0]}`);
  assert(distinct.size > done / 4, `only ${distinct.size} different answers in ${done} runs`);
}

// ---- random valid values, and broken ones ---------------------------------------------------------------------------

const TEXTS = ["", "a", "Hello there", 'say "hi"', "back\\slash", "line\nbreak\tand\u0001", "é € 緑茶 😀", "x".repeat(40), "{not: json}"];
function sample(schema, root, rand, depth = 0) {
  const pickOf = (list) => list[Math.floor(rand() * list.length)];
  if (schema.$ref) return sample(schema.$ref.split("/").slice(1).reduce((at, k) => at[k], root), root, rand, depth);
  if ("const" in schema) return schema.const;
  if (schema.enum) return pickOf(schema.enum);
  if (schema.anyOf ?? schema.oneOf) return sample(pickOf(schema.anyOf ?? schema.oneOf), root, rand, depth);
  let type = schema.type ?? (schema.properties ? "object" : schema.items ? "array" : pickOf(depth > 2 ? ["string", "integer", "null"] : ["string", "integer", "null", "boolean", "number", "array", "object"]));
  if (Array.isArray(type)) type = pickOf(type);
  if (type === "null") return null;
  if (type === "boolean") return rand() < 0.5;
  if (type === "integer" || type === "number") {
    let lo = schema.minimum ?? schema.exclusiveMinimum ?? -1000, hi = schema.maximum ?? schema.exclusiveMaximum ?? Math.max(lo, 0) + 2000;
    if (schema.minimum === undefined && schema.exclusiveMinimum === undefined) lo = Math.min(lo, hi - 2000);
    lo = Math.max(lo, -1e9); hi = Math.min(hi, 1e9);
    for (let i = 0; i < 100; i++) {
      const raw = lo + rand() * (hi - lo), v = type === "integer" ? Math.round(raw) : Number(raw.toFixed(3));
      if (v >= lo && v <= hi && v !== schema.exclusiveMinimum && v !== schema.exclusiveMaximum) return v;
    }
    return type === "integer" ? Math.ceil(lo) : lo;
  }
  if (type === "string") {
    const min = schema.minLength ?? 0, max = schema.maxLength ?? min + 60;
    let chars = [...pickOf(TEXTS)];
    while (chars.length < min) chars.push("y");
    return chars.slice(0, max).join("");
  }
  if (type === "array") {
    const min = schema.minItems ?? 0, max = schema.maxItems ?? min + (depth > 2 ? 0 : 3);
    const n = min + Math.floor(rand() * (max - min + 1));
    return Array.from({ length: n }, () => sample(schema.items ?? {}, root, rand, depth + 1));
  }
  if (!schema.properties) return schema.additionalProperties === false || depth > 2 ? {} : { some: sample({}, root, rand, depth + 1), 'k"ey': 1 };
  const out = {};
  for (const [key, child] of Object.entries(schema.properties)) {
    if (schema.required?.includes(key) || rand() < 0.5) out[key] = sample(child, root, rand, depth + 1);
  }
  return out;
}

const accepted = (schema, text) => {
  const m = matcher(schema);
  for (const byte of encoder.encode(text)) if (!m.push(Uint8Array.of(byte))) return false;
  return m.complete;
};
const all = [...dev.map(([, s]) => s), ...coverage];

await check("accepts", () => {
  const rand = random(11);
  let n = 0;
  for (const [i, schema] of all.entries()) {
    const validate = validator(schema);
    for (let k = 0; k < 40; k++) {
      const value = sample(schema, schema, rand), text = JSON.stringify(value);
      if (!validate(value)) continue;
      n++;
      assert(accepted(schema, text), `schema ${i} refused a valid value: ${text}`);
    }
  }
  assert(n > 2000, `only ${n} values`);
});

function broken(value, rand) {
  if (Array.isArray(value)) return [value.slice(1), [...value, ...value, ...value], [...value, { zz: 1 }], value.map((v, i) => (i ? v : broken(v, rand)[0]))];
  if (value && typeof value === "object") {
    const keys = Object.keys(value), k = keys[Math.floor(rand() * keys.length)];
    if (!k) return [[], "x", { zz: 1 }];
    const { [k]: _, ...less } = value;
    return [less, { ...value, zz: 1 }, { ...value, [k]: broken(value[k], rand)[0] }, Object.values(value)];
  }
  if (typeof value === "number") return [String(value), value + 1_000_000, value - 1_000_000, value + 0.5];
  if (typeof value === "string") return [5, value + "y".repeat(80), "zzz"];
  return [0, "true"];
}

await check("rejects", () => {
  const rand = random(12);
  let n = 0;
  for (const [i, schema] of all.entries()) {
    const validate = validator(schema);
    for (let k = 0; k < 12; k++) {
      for (const value of broken(sample(schema, schema, rand), rand)) {
        if (value === undefined || validate(value)) continue;
        n++;
        assert(!accepted(schema, JSON.stringify(value)), `schema ${i} accepted an invalid value: ${JSON.stringify(value)}`);
      }
    }
  }
  assert(n > 1500, `only ${n} values`);
  const pair = { type: "object", properties: { a: { type: "integer" }, b: { type: "string" } }, required: ["a", "b"] };
  for (const text of ['{ "a":1,"b":""}', '{"a":1, "b":""}', '{"a": 1,"b":""}', ' {"a":1,"b":""}', '{"a":01,"b":""}', '{"a":1,"b":"",}', '{a:1,"b":""}', '{"b":"","a":1}', '{"a":1,"b":"\u0001"}', '{"a":1,"b":""}x', '{"a":1,"b":""}{']) {
    assert(!accepted(pair, text), `accepted ${text}`);
  }
  for (const bytes of [[0xc0, 0xaf], [0x80], [0xed, 0xa0, 0x80], [0xf5, 0x80, 0x80, 0x80], [0xe2, 0x22]]) {
    const m = matcher({ type: "string" });
    assert(!(m.push(Uint8Array.of(0x22, ...bytes, 0x22)) && m.complete), `accepted bad UTF-8 ${bytes}`);
  }
  assert(!accepted({ type: "number" }, "1".repeat(400)), "a number too large to read");
});

await check("push-is-atomic", () => {
  const m = matcher({ type: "object", properties: { a: { type: "integer" } }, required: ["a"] });
  assert(m.push(encoder.encode('{"a"')), "start");
  assert(!m.push(encoder.encode(":5x")), "took a bad chunk");
  assert(!m.push(encoder.encode(":5}}")), "took a chunk past the end");
  assert(m.push(encoder.encode(":5")) && !m.complete && !m.closed, "state after refusing");
  assert(m.push(encoder.encode("}")) && m.complete && m.closed, "end");
  const n = matcher({ type: "integer" });
  assert(n.push(encoder.encode("12")) && n.complete && !n.closed, "a number may go on");
});

await check("refused", () => {
  assert(jsonMatcher, loadError?.message);
  const problems = [];
  for (const [schema, keyword, at] of refused) {
    try { matcher(schema); problems.push(`${keyword} was accepted`); }
    catch (error) {
      if (error.name !== "PulseSchemaError" || !error.message.includes(`"${keyword}"`) || !error.message.includes(at)) problems.push(`${keyword} at ${at}: ${error.name}: ${error.message}`);
    }
  }
  assert(!problems.length, problems.join(" | "));
});

await check("fuzz-dev", () => fuzz(all, 7000, 1));
await check("fuzz-heldback", () => {
  try { fuzz(heldback.map(([, s]) => s), 3000, 2); }
  catch (error) { throw new Error(error.message.split(", first:")[0].split(" different")[0]); } // totals only
});

// ---- the AI SDK, with a fake model ----------------------------------------------------------------------------------

const person = { type: "object", properties: { a: { type: "integer" } }, required: ["a"], additionalProperties: false };
function fake(text, { finishReason = "stop" } = {}) {
  const calls = [];
  const stats = { reusedTokens: 0, promptTokens: 9, newTokens: 4, tokenizeMs: 0, prefillMs: 0, ttftMs: 0, decodeMs: 0, decodeTokensPerSec: 0 };
  return {
    model: "fake", name: "Fake", calls,
    stream(messages, options = {}) {
      calls.push({ messages, options });
      const cut = finishReason === "length" && options.schema !== undefined;
      const result = cut
        ? Promise.reject(Object.assign(new Error("Pulse: the JSON was cut off"), { name: "PulseJsonError", text, finishReason: "length", stats }))
        : Promise.resolve({ text, finishReason, stats });
      result.catch(() => {});
      let sent = false;
      return {
        result, text: () => result.then((r) => r.text), abort() {},
        [Symbol.asyncIterator]() { return this; },
        async next() {
          if (!sent) { sent = true; return { value: text, done: false }; }
          await result;
          return { value: undefined, done: true };
        },
        async return() { return { value: undefined, done: true }; },
      };
    },
    generate(m, o) { return this.stream(m, o).result; },
    dispose() {},
  };
}

await check("sdk-schema", async () => {
  const ai = fake('{"a":1}'), model = pulse(ai);
  const r = await generateText({ model, prompt: "hi", output: Output.object({ schema: jsonSchema(person) }) });
  assert(r.output.a === 1 && r.warnings.length === 0, JSON.stringify([r.output, r.warnings]));
  const s = streamText({ model, prompt: "hi", output: Output.object({ schema: jsonSchema(person) }) });
  assert((await s.output).a === 1 && (await s.warnings).length === 0, "stream");
  for (const { options, messages } of ai.calls) {
    assert(JSON.stringify(options.schema) === JSON.stringify(person), `schema: ${JSON.stringify(options.schema)}`);
    assert(options.addSchemaToPrompt !== false && messages.length === 1, "the engine adds the schema to the prompt");
  }
  const plain = fake("hi");
  await generateText({ model: pulse(plain), prompt: "hi" });
  assert(plain.calls[0].options.schema === undefined, "no schema without a JSON response format");
});
await check("sdk-any-json", async () => {
  const ai = fake("[1]");
  const r = await generateText({ model: pulse(ai), prompt: "hi", output: Output.json() });
  assert(r.output[0] === 1 && r.warnings.length === 0, JSON.stringify(r.warnings));
  assert(JSON.stringify(ai.calls[0].options.schema) === "{}", JSON.stringify(ai.calls[0].options.schema));
});
await check("sdk-prompt-option", async () => {
  const ai = fake('{"a":1}');
  await generateText({ model: pulse(ai), prompt: "hi", output: Output.object({ schema: jsonSchema(person) }), providerOptions: { pulse: { addSchemaToPrompt: false } } });
  assert(ai.calls[0].options.addSchemaToPrompt === false, JSON.stringify(ai.calls[0].options));
});
await check("sdk-truncated", async () => {
  for (const run of [
    () => generateText({ model: pulse(fake('{"a":1', { finishReason: "length" })), prompt: "hi", maxRetries: 0, output: Output.object({ schema: jsonSchema(person) }) }).then((r) => r.output),
    () => { const s = streamText({ model: pulse(fake('{"a":1', { finishReason: "length" })), prompt: "hi", output: Output.object({ schema: jsonSchema(person) }), onError() {} }); return s.output; },
  ]) {
    let got, thrown;
    try { got = await run(); } catch (error) { thrown = error; }
    assert(thrown && got === undefined, `returned ${JSON.stringify(got)}`);
    assert(!/TypeError|ReferenceError/.test(thrown.name), thrown.message);
  }
  const s = streamText({ model: pulse(fake('{"a":1', { finishReason: "length" })), prompt: "hi", output: Output.object({ schema: jsonSchema(person) }), onError() {} });
  let text = "";
  for await (const piece of s.textStream) text += piece;
  assert(text === '{"a":1' && (await s.finishReason) === "length", `${text} ${await s.finishReason}`);
});
await check("sdk-truncated-parseable", async () => {
  // "12" may be the start of "123": it parses, and must still not come back as a finished object.
  const model = () => pulse(fake("12", { finishReason: "length" }));
  let got;
  try { got = (await generateText({ model: model(), prompt: "hi", maxRetries: 0, output: Output.json() })).output; }
  catch (error) { assert(/cut off|No output|No object/i.test(error.message), error.message); return; }
  throw new Error(`returned ${JSON.stringify(got)}`);
});
