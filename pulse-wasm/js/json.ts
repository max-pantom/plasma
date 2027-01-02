// JSON that matches a JSON Schema by construction: a byte-level grammar of the allowed answers, and the choice of the next
// token among those it accepts. Loaded only when generate() is given a schema. The output is compact JSON, with object keys
// in the schema's order. Every accepted prefix can be completed, so generation never reaches a dead end.

type Schema = Record<string, any>;
type Node =
  | { k: "lit"; texts: Uint8Array[] }
  | { k: "string"; min: number; max: number }
  | { k: "number"; integer: boolean; range: Range | null }
  | { k: "array"; items: Node; min: number; max: number; free?: boolean }
  | { k: "object"; keys: Uint8Array[]; values: Node[]; required: boolean[] }
  | { k: "map"; value: Node; free?: boolean }
  | { k: "alt"; options: Node[] };
/** Bounds as whole numbers of 10^-scale, both inclusive, so that no rounding can let a value slip past them. */
interface Range { lo: bigint | null; hi: bigint | null; scale: number }

// Where we are inside one value, and (`up`) what comes after it. Frames are never changed, so a state can be kept while
// tokens are tried against it. null means the whole answer is written.
interface Frame {
  node: Node;
  up: Frame | null;
  depth: number;
  p: number;
  n: number;                // characters, items, or the next property
  at?: number;              // lit and object keys: bytes matched so far
  live?: number[];          // lit and object keys: which texts still match
  need?: number; lo?: number; hi?: number; // the rest of a UTF-8 character
  sign?: string; whole?: string; frac?: string; exp?: string; // the number so far
}

const encoder = new TextEncoder();
const MAX_DEPTH = 32, MAX_DIGITS = 15;

// ---- the schema ---------------------------------------------------------------------------------------------------------

const ANNOTATIONS = ["$schema", "$id", "$comment", "$defs", "definitions", "title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly"];
const KEYWORDS = ["type", "properties", "required", "additionalProperties", "items", "enum", "const", "anyOf", "oneOf", "$ref",
  "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];

function refuse(keyword: string, path: string): never {
  const error = new Error(`Pulse: unsupported "${keyword}" at ${path}. The schema cannot be enforced as written.`);
  error.name = "PulseSchemaError";
  throw error;
}

const STRING: Node = { k: "string", min: 0, max: Infinity };
const NULL: Node = { k: "lit", texts: [encoder.encode("null")] };
const BOOLEAN: Node = { k: "lit", texts: [encoder.encode("true"), encoder.encode("false")] };
const ANY: Node = { k: "alt", options: [] };
ANY.options.push(STRING, { k: "number", integer: false, range: null }, BOOLEAN, NULL,
  { k: "array", items: ANY, min: 0, max: Infinity, free: true }, { k: "map", value: ANY, free: true });

const only = (schema: Schema, allowed: string, path: string) => {
  for (const key of Object.keys(schema)) if (key !== allowed && !ANNOTATIONS.includes(key)) refuse(key, path);
};

function follow(ref: string, root: Schema, path: string): Schema {
  if (ref === "#") return root;
  if (!ref.startsWith("#/")) refuse("$ref", path);
  let at: any = root;
  for (const part of ref.slice(2).split("/")) at = at?.[part.replaceAll("~1", "/").replaceAll("~0", "~")];
  if (!at || typeof at !== "object") refuse("$ref", path);
  return at;
}

function compile(schema: any, path: string, root: Schema, seen: Set<string>): Node {
  if (schema === true) return ANY;
  if (!schema || typeof schema !== "object" || Array.isArray(schema)) refuse(String(schema), path);
  for (const key of Object.keys(schema)) if (!KEYWORDS.includes(key) && !ANNOTATIONS.includes(key)) refuse(key, path);
  const child = (value: any, at: string) => compile(value, at, root, seen);

  if (schema.$ref !== undefined) {
    only(schema, "$ref", path);
    if (seen.has(schema.$ref)) refuse("$ref", path); // a schema that contains itself
    seen.add(schema.$ref);
    const node = compile(follow(schema.$ref, root, path), path, root, seen);
    seen.delete(schema.$ref);
    return node;
  }

  if ("const" in schema || schema.enum !== undefined) {
    const { const: constant, enum: list, ...rest } = schema;
    let values: unknown[] = list ?? [constant];
    if (list && "const" in schema) values = values.filter((v) => JSON.stringify(v) === JSON.stringify(constant));
    let texts = values.map((value) => encoder.encode(JSON.stringify(value)));
    if (Object.keys(rest).some((key) => !ANNOTATIONS.includes(key))) {
      const node = child(rest, path);
      texts = texts.filter((text) => advance([start(node, null)], text)?.some(finished));
    }
    if (!texts.length) refuse(list ? "enum" : "const", path);
    return { k: "lit", texts };
  }

  const union = schema.anyOf !== undefined ? "anyOf" : schema.oneOf !== undefined ? "oneOf" : null;
  if (union) {
    only(schema, union, path);
    const branches: Schema[] = schema[union];
    if (!Array.isArray(branches) || !branches.length) refuse(union, path);
    // "oneOf" forbids a value that fits two branches, which a choice between them cannot promise unless they cannot overlap.
    if (union === "oneOf") for (let i = 0; i < branches.length; i++) for (let j = 0; j < i; j++) {
      if (!disjoint(branches[i], branches[j], root, path)) refuse("oneOf", path);
    }
    return { k: "alt", options: branches.map((branch) => child(branch, path)) };
  }

  let type: string | string[] | undefined = schema.type;
  if (type === undefined) {
    if (["properties", "required", "additionalProperties"].some((k) => k in schema)) type = "object";
    else if (["items", "minItems", "maxItems"].some((k) => k in schema)) type = "array";
    else {
      const constraint = Object.keys(schema).find((key) => !ANNOTATIONS.includes(key));
      if (constraint) refuse(constraint, path); // it only means something for one type
      return ANY;
    }
  }
  if (Array.isArray(type)) {
    if (!type.length) refuse("type", path);
    return { k: "alt", options: type.map((one) => child({ ...schema, type: one }, path)) };
  }

  const count = (low: string, high: string) => {
    const min: number = schema[low] ?? 0, max: number = schema[high] ?? Infinity;
    if (min > max) refuse(low, path);
    return { min, max };
  };
  if (type === "null") return NULL;
  if (type === "boolean") return BOOLEAN;
  if (type === "string") return { k: "string", ...count("minLength", "maxLength") };
  if (type === "number" || type === "integer") return numberNode(schema, type === "integer", path);
  if (type === "array") {
    if (Array.isArray(schema.items)) refuse("items", path); // one schema per position (a tuple) is not supported
    const { min, max } = count("minItems", "maxItems");
    return { k: "array", items: max === 0 || schema.items === undefined ? ANY : child(schema.items, `${path}[]`), min, max };
  }
  if (type !== "object") refuse("type", path);

  const extra = schema.additionalProperties;
  if (extra !== undefined && typeof extra !== "boolean") refuse("additionalProperties", path);
  const required: string[] = schema.required ?? [];
  if (required.some((name) => !schema.properties || !Object.hasOwn(schema.properties, name))) refuse("required", path);
  if (!schema.properties) return extra === false ? { k: "lit", texts: [encoder.encode("{}")] } : { k: "map", value: ANY };
  const names = Object.keys(schema.properties);
  return {
    k: "object",
    keys: names.map((name) => encoder.encode(`${JSON.stringify(name)}:`)),
    values: names.map((name) => child(schema.properties[name], `${path}.${name}`)),
    required: names.map((name) => required.includes(name)),
  };
}

function typesOf(schema: Schema): string[] | null {
  if ("const" in schema || schema.enum) {
    return (schema.enum ?? [schema.const]).map((v: unknown) => v === null ? "null" : Array.isArray(v) ? "array" : typeof v);
  }
  if (!schema.type) return null;
  return [schema.type].flat().map((t: string) => (t === "integer" ? "number" : t));
}

/** True only when no value can fit both. */
function disjoint(a: Schema, b: Schema, root: Schema, path: string): boolean {
  if (a.$ref) a = follow(a.$ref, root, path);
  if (b.$ref) b = follow(b.$ref, root, path);
  const x = typesOf(a), y = typesOf(b);
  if (x && y && !x.some((t) => y.includes(t))) return true;
  if (a.type !== "object" || b.type !== "object") return false;
  const values = (s: Schema): string[] | null => s && ("const" in s || s.enum) ? (s.enum ?? [s.const]).map((v: unknown) => JSON.stringify(v)) : null;
  return (a.required ?? []).some((name: string) => {
    if (!b.required?.includes(name)) return false;
    const p = values(a.properties?.[name]), q = values(b.properties?.[name]);
    return !!p && !!q && !p.some((v) => q.includes(v));
  });
}

// ---- numbers ------------------------------------------------------------------------------------------------------------

/** Splits a finite number into digits and a power of ten, exactly as it is written. */
function decimal(value: number): { digits: bigint; exp: number } {
  const [, sign, whole, frac = "", exp = "0"] = /^(-?)(\d+)(?:\.(\d+))?(?:e([+-]\d+))?$/.exec(String(value))!;
  return { digits: BigInt(sign + whole + frac), exp: Number(exp) - frac.length };
}

/** value × 10^scale, rounded down or up to a whole number. */
function scaled(value: number, scale: number, up: boolean): bigint {
  const { digits, exp } = decimal(value), shift = exp + scale;
  if (shift >= 0) return digits * 10n ** BigInt(shift);
  const unit = 10n ** BigInt(-shift), down = digits / unit - (digits < 0n && digits % unit ? 1n : 0n);
  return up && digits % unit ? down + 1n : down;
}

function numberNode(schema: Schema, integer: boolean, path: string): Node {
  const { minimum, maximum, exclusiveMinimum: above, exclusiveMaximum: below } = schema;
  const given = [minimum, maximum, above, below].filter((v) => v !== undefined);
  if (!given.length) return { k: "number", integer, range: null };
  for (const v of given) if (!Number.isFinite(v)) refuse("minimum", path);
  const scale = integer ? 0 : Math.min(12, Math.max(6, ...given.map((v) => -decimal(v).exp)));
  let lo: bigint | null = null, hi: bigint | null = null;
  const raise = (v: bigint) => { if (lo === null || v > lo) lo = v; };
  const lower = (v: bigint) => { if (hi === null || v < hi) hi = v; };
  if (minimum !== undefined) raise(scaled(minimum, scale, true));
  if (above !== undefined) raise(scaled(above, scale, false) + 1n);
  if (maximum !== undefined) lower(scaled(maximum, scale, false));
  if (below !== undefined) lower(scaled(below, scale, true) - 1n);
  if (lo !== null && hi !== null && lo > hi) refuse("minimum", path);
  const range = { lo, hi, scale };
  if (!reachable(range, "", "", undefined) && !reachable(range, "-", "", undefined)) refuse("minimum", path);
  return { k: "number", integer, range };
}

/** Can a number that starts like this still end up inside the range? */
function reachable({ lo, hi, scale }: Range, sign: string, whole: string, frac: string | undefined): boolean {
  const one = 10n ** BigInt(scale);
  const meets = (a: bigint, b: bigint) => {
    if (sign) [a, b] = [-b, -a];
    return (lo === null || b >= lo) && (hi === null || a <= hi);
  };
  if (!whole) return meets(0n, 10n ** BigInt(MAX_DIGITS) * one - 1n);
  if (frac !== undefined) {
    const step = 10n ** BigInt(scale - frac.length), from = BigInt(whole) * one + BigInt(frac || "0") * step;
    return meets(from, from + step - 1n);
  }
  if (whole === "0") return meets(0n, one - 1n);
  const digits = BigInt(whole);
  for (let k = 0n; k <= BigInt(MAX_DIGITS - whole.length); k++) {
    if (meets(digits * 10n ** k * one, (digits + 1n) * 10n ** k * one - 1n)) return true;
  }
  return false;
}

/** The number so far plus one byte, or null if that byte cannot be part of it. */
function digit(f: Frame, byte: number): Frame | null {
  const node = f.node as Extract<Node, { k: "number" }>, c = String.fromCharCode(byte);
  let { sign = "", whole = "", frac, exp } = f;
  if (c >= "0" && c <= "9") {
    if (exp !== undefined) { if (exp.replace(/[+-]/, "").length >= 2) return null; exp += c; }
    else if (frac !== undefined) { if (frac.length >= (node.range?.scale ?? MAX_DIGITS)) return null; frac += c; }
    else { if (whole === "0" || whole.length >= MAX_DIGITS) return null; whole += c; }
  } else if (c === "-") {
    if (exp === "e") exp = "e-";
    else if (!sign && !whole) sign = "-";
    else return null;
  } else if (c === "+") {
    if (exp !== "e") return null;
    exp = "e+";
  } else if (c === ".") {
    if (node.integer || !whole || frac !== undefined || exp !== undefined) return null;
    frac = "";
  } else if (c === "e" || c === "E") {
    if (node.integer || node.range || !whole || frac === "" || exp !== undefined) return null;
    exp = "e";
  } else return null;
  if (node.range && !reachable(node.range, sign, whole, frac)) return null;
  return { ...f, sign, whole, frac, exp };
}

/** Is the number so far a whole number that fits? */
function fits(f: Frame): boolean {
  const { range } = f.node as Extract<Node, { k: "number" }>;
  const { sign = "", whole, frac, exp } = f;
  if (!whole || frac === "" || (exp !== undefined && !/\d$/.test(exp))) return false;
  if (!range) return true;
  const value = BigInt(sign + whole + (frac ?? "").padEnd(range.scale, "0"));
  return (range.lo === null || value >= range.lo) && (range.hi === null || value <= range.hi);
}

// ---- reading bytes ------------------------------------------------------------------------------------------------------

const start = (node: Node, up: Frame | null): Frame => ({ node, up, depth: up ? up.depth + 1 : 0, p: 0, n: 0 });
const HEX = /^[0-9a-fA-F]$/;

/** Adds to `out` every state that can follow `f` after this byte. */
function step(f: Frame, byte: number, out: (Frame | null)[]): void {
  const node = f.node;
  switch (node.k) {
    case "alt":
      for (const option of node.options) step({ ...start(option, f.up), depth: f.depth }, byte, out);
      return;
    case "lit": {
      const at = f.at ?? 0;
      const live = (f.live ?? node.texts.map((_, i) => i)).filter((i) => node.texts[i][at] === byte);
      if (live.some((i) => node.texts[i].length === at + 1)) out.push(f.up);
      const longer = live.filter((i) => node.texts[i].length > at + 1);
      if (longer.length) out.push({ ...f, at: at + 1, live: longer });
      return;
    }
    case "string": {
      // p: 0 before the quote, 1 inside, 2 after a backslash, 3 in \uXXXX (at: digits read, lo: the first was a D)
      if (f.p === 0) { if (byte === 34) out.push({ ...f, p: 1 }); return; }
      if (f.need) {
        if (byte >= f.lo! && byte <= f.hi!) out.push({ ...f, need: f.need - 1, lo: 0x80, hi: 0xbf });
        return;
      }
      if (f.p === 2) {
        if (byte === 117) out.push({ ...f, p: 3, at: 0 });
        else if ('"\\/bfnrt'.includes(String.fromCharCode(byte))) out.push({ ...f, p: 1, n: f.n + 1 });
        return;
      }
      if (f.p === 3) {
        const c = String.fromCharCode(byte), at = f.at!;
        // No surrogate halves: D800 to DFFF are not characters. The model can write such characters as they are.
        if (!HEX.test(c) || (at === 1 && f.lo && c > "7")) return;
        out.push(at === 3 ? { ...f, p: 1, n: f.n + 1, at: 0, lo: 0 } : { ...f, at: at + 1, lo: at === 0 ? Number(c === "d" || c === "D") : f.lo });
        return;
      }
      if (byte === 34) { if (f.n >= node.min) out.push(f.up); return; }
      if (f.n >= node.max || byte < 32) return;
      if (byte === 92) out.push({ ...f, p: 2 });
      else if (byte < 0x80) out.push({ ...f, n: f.n + 1 });
      else if (byte >= 0xc2 && byte <= 0xf4) {
        const need = byte < 0xe0 ? 1 : byte < 0xf0 ? 2 : 3;
        const lo = byte === 0xe0 ? 0xa0 : byte === 0xf0 ? 0x90 : 0x80, hi = byte === 0xed ? 0x9f : byte === 0xf4 ? 0x8f : 0xbf;
        out.push({ ...f, n: f.n + 1, need, lo, hi });
      }
      return;
    }
    case "number": {
      const next = digit(f, byte);
      if (next) out.push(next);
      else if (fits(f) && f.up) step(f.up, byte, out); // the number ended; the byte belongs to what follows
      return;
    }
    case "array": {
      // p: 0 before "[", 1 after it, 2 after an item, 3 after a comma
      if (f.p === 0) { if (byte === 91 && !(node.free && f.depth >= MAX_DEPTH)) out.push({ ...f, p: 1 }); return; }
      if (f.p !== 3 && byte === 93) { if (f.n >= node.min) out.push(f.up); return; }
      if (f.p === 2) { if (byte === 44 && f.n < node.max) out.push({ ...f, p: 3 }); return; }
      if (f.n < node.max) step(start(node.items, { ...f, p: 2, n: f.n + 1 }), byte, out);
      return;
    }
    case "object": {
      // p: 0 before "{", 1 after it, 2 after a value, 3 after a comma, 4 inside a key
      if (f.p === 0) { if (byte === 123) out.push({ ...f, p: 1 }); return; }
      const owing = node.required.indexOf(true, f.n);
      if ((f.p === 1 || f.p === 2) && byte === 125) { if (owing < 0) out.push(f.up); return; }
      if (f.p === 2) { if (byte === 44 && f.n < node.keys.length) out.push({ ...f, p: 3 }); return; }
      const at = f.p === 4 ? f.at! : 0;
      // The next key may be any up to, and including, the next required one.
      const from = f.p === 4 ? f.live! : Array.from({ length: (owing < 0 ? node.keys.length : owing + 1) - f.n }, (_, i) => f.n + i);
      const live: number[] = [];
      for (const i of from) {
        if (node.keys[i][at] !== byte) continue;
        if (node.keys[i].length === at + 1) out.push(start(node.values[i], { ...f, p: 2, n: i + 1, live: undefined }));
        else live.push(i);
      }
      if (live.length) out.push({ ...f, p: 4, at: at + 1, live });
      return;
    }
    case "map": {
      // p: 0 before "{", 1 after it, 2 after a value, 3 after a comma, 4 after a key
      if (f.p === 0) { if (byte === 123 && !(node.free && f.depth >= MAX_DEPTH)) out.push({ ...f, p: 1 }); return; }
      if (f.p === 4) { if (byte === 58) out.push(start(node.value, { ...f, p: 2 })); return; }
      if ((f.p === 1 || f.p === 2) && byte === 125) { out.push(f.up); return; }
      if (f.p === 2) { if (byte === 44) out.push({ ...f, p: 3 }); return; }
      step(start(STRING, { ...f, p: 4 }), byte, out);
    }
  }
}

/** The states after these bytes, or null if no answer starts that way. */
function advance(states: (Frame | null)[], bytes: Uint8Array): (Frame | null)[] | null {
  for (const byte of bytes) {
    const next: (Frame | null)[] = [];
    for (const state of states) if (state) step(state, byte, next);
    if (!next.length) return null;
    states = next.length > 8 ? unique(next) : next;
  }
  return states;
}

/** Overlapping choices can reach the same state twice. */
function unique(states: (Frame | null)[]) {
  const ids = new Map<Node, number>();
  const key = (f: Frame | null): string => {
    if (!f) return "";
    if (!ids.has(f.node)) ids.set(f.node, ids.size);
    const { node: _, up, ...rest } = f;
    return `${ids.get(f.node)}${JSON.stringify(rest)}${key(up)}`;
  };
  return [...new Map(states.map((state) => [key(state), state])).values()];
}

const finished = (f: Frame | null) => f === null || (f.node.k === "number" && !f.up && fits(f));
const goesOn = (f: Frame | null) => f !== null && (f.node.k !== "number" || !!f.up || [..."0123456789.eE+-"].some((c) => digit(f, c.charCodeAt(0))));

const closed = (states: (Frame | null)[]) => states.some(finished) && !states.some(goesOn);
const rootOf = (schema: any) => start(compile(schema, "$", schema, new Set(["#"])), null);

/** A schema as a reader of bytes: push() takes them, or refuses and changes nothing. */
export function jsonMatcher(schema: unknown) {
  let states: (Frame | null)[] = [rootOf(schema)];
  return {
    push(bytes: Uint8Array): boolean {
      const next = advance(states, bytes);
      if (next) states = next;
      return !!next;
    },
    /** The text so far is a whole value that matches. */
    get complete() { return states.some(finished); },
    /** Nothing more may follow. */
    get closed() { return closed(states); },
  };
}

// ---- for the engine -----------------------------------------------------------------------------------------------------

interface Tokens {
  count: number;
  bytes(id: number): Uint8Array;
  isStop(id: number): boolean;
}
interface ChatTurn { role: string; content: string }

/** Tells the model what the fields mean. Without this it only feels the limits, not the intent. */
function instructed(messages: ChatTurn[], schema: Schema): ChatTurn[] {
  const any = !Object.keys(schema).length;
  const text = any ? "Reply with only JSON. No other text." : `Reply with only JSON that matches this JSON Schema. No other text.\n${JSON.stringify(schema)}`;
  if (messages[0]?.role !== "system") return [{ role: "system", content: text }, ...messages];
  return [{ role: "system", content: `${messages[0].content}\n\n${text}` }, ...messages.slice(1)];
}

/** The choice of tokens for one answer. Throws PulseSchemaError before anything is generated. */
export function constrain(schema: any, messages: unknown, addSchemaToPrompt: boolean, tokens: Tokens) {
  let states: (Frame | null)[] = [rootOf(schema)];
  const first = new Int8Array(256); // 1: some answer goes on with this byte, -1: none does
  const allowed = (id: number) => {
    if (tokens.isStop(id)) return states.some(finished);
    const bytes = tokens.bytes(id);
    const n = bytes.length;
    // Control tokens such as <|im_start|> are not text of an answer, though their letters would fit in a string.
    if (!n || (bytes[0] === 60 && bytes[1] === 124 && bytes[n - 2] === 124 && bytes[n - 1] === 62)) return false;
    first[bytes[0]] ||= advance(states, bytes.subarray(0, 1)) ? 1 : -1;
    return first[bytes[0]] === 1 && (n === 1 || !!advance(states, bytes));
  };
  return {
    messages: addSchemaToPrompt && Array.isArray(messages) ? instructed(messages, schema) : messages,
    /** The allowed tokens with the highest scores, best first. Only tokens that could rank are tried. */
    best(logits: Float32Array, want: number): [id: number, score: number][] {
      const found: [number, number][] = [];
      let worst = -Infinity;
      for (let id = 0; id < tokens.count; id++) {
        const score = logits[id];
        if (!(score > worst) || !allowed(id)) continue;
        let at = found.length;
        while (at > 0 && found[at - 1][1] < score) at--;
        found.splice(at, 0, [id, score]);
        if (found.length > want) found.pop();
        if (found.length === want) worst = found[want - 1][1];
      }
      if (!found.length) throw new Error("Pulse: no token can continue this JSON");
      return found;
    },
    /** Takes the chosen token. True when the answer is whole and nothing may follow. */
    accept(id: number): boolean {
      states = advance(states, tokens.bytes(id))!;
      first.fill(0);
      return closed(states);
    },
  };
}
