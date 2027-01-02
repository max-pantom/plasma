// Held back: written before any implementation and only ever reported as a total. Do not tune on these.
const S = (p, extra = {}) => ({ type: "object", properties: p, required: Object.keys(p), additionalProperties: false, ...extra });
const str = { type: "string" }, int = { type: "integer" }, num = { type: "number" }, bool = { type: "boolean" };
const arr = (items, o = {}) => ({ type: "array", items, ...o }), en = (...e) => ({ type: "string", enum: e });

export const heldback = [
  ["Invent a pet.", { $schema: "http://json-schema.org/draft-07/schema#", ...S({ name: str, species: en("cat", "dog", "fish"), age: { type: "integer", minimum: 0, maximum: 30 } }) }],
  ["Rate your confidence that water boils at 100 C.", S({ confidence: { type: "number", minimum: 0, maximum: 1 }, checked: bool })],
  ["Give a ticket code for a lost bag.", S({ code: { type: "string", minLength: 4, maxLength: 8 }, note: { type: "string", maxLength: 40 } })],
  ["Book a table for four at seven.", { ...S({ guests: { $ref: "#/$defs/count" }, hour: { $ref: "#/$defs/count" } }), $defs: { count: { type: "integer", minimum: 1, maximum: 23 } } }],
  ["Is the shop open? It closed an hour ago.", { oneOf: [S({ state: { type: "string", const: "open" }, until: str }), S({ state: { type: "string", const: "closed" }, reason: str })] }],
  ["List three European capitals.", arr(str, { minItems: 3, maxItems: 3 })],
  ["Answer with yes or no: is ice cold?", en("yes", "no")],
  ["Choose a lucky number.", { type: "integer", enum: [3, 7, 13] }],
  ["Say hello in French and German.", S({ "in French": str, "in German": str, extra: { type: "null" } })],
  ["Pick a drink for a hot day.", S({ drink: en("café glacé", "té verde", "緑茶"), cold: { const: true } })],
  ["Describe a meeting with two people and their tasks.", S({ people: arr(S({ name: str, tasks: arr(str, { maxItems: 2 }), lead: bool }), { minItems: 2, maxItems: 2 }) })],
  ["Record a temperature of minus five degrees.", S({ celsius: { type: "integer", minimum: -50, maximum: 60 }, fahrenheit: num, unit: { type: ["string", "null"] } })],
];
