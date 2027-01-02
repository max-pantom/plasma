// More schemas for the no-GPU checks, and everything that must be refused.
const str = { type: "string" }, int = { type: "integer" }, num = { type: "number" };
const obj = (properties, required = Object.keys(properties)) => ({ type: "object", properties, required, additionalProperties: false });

export const coverage = [
  {}, { type: "object" }, { type: "array" }, str, int, num, { type: "boolean" }, { type: "null" },
  { type: ["integer", "null"] }, { type: ["string", "array"], items: int, maxLength: 3 },
  { type: "integer", minimum: 5, maximum: 5 }, { type: "integer", minimum: -20, maximum: -3 },
  { type: "integer", exclusiveMinimum: 0, exclusiveMaximum: 3 }, { type: "integer", minimum: -9007199254740991, maximum: 9007199254740991 },
  { type: "integer", minimum: 1000 }, { type: "integer", maximum: -1000 },
  { type: "number", minimum: 0.5, maximum: 0.75 }, { type: "number", exclusiveMinimum: 0, maximum: 1 },
  { type: "number", minimum: -2.5, exclusiveMaximum: -2.25 }, { type: "number", minimum: 99.99, maximum: 100 },
  { type: "string", minLength: 3, maxLength: 3 }, { type: "string", minLength: 0, maxLength: 0 },
  obj({ a: str, b: int, c: num, d: str }, []), obj({ a: str, b: int, c: num, d: str }, ["b"]), obj({ a: str, b: int, c: num }, ["c"]), obj({}),
  obj({ 'q"uote': str, "sp ace": int, "é": num, "a\\b": str }),
  { type: "array", items: int, minItems: 2, maxItems: 4 }, { type: "array", items: int, maxItems: 0 }, { type: "array", items: { type: "array", items: str, maxItems: 2 } },
  { anyOf: [int, str, { type: "null" }] }, { anyOf: [obj({ a: int }), obj({ a: str, b: str })] }, { anyOf: [{ const: 1 }, { const: 12 }, { const: 123 }] },
  { enum: ["a", "ab", "abc", 1, 12, true, null, [1, 2], { k: "v" }] }, { const: { nested: [1, "two", false] } },
  { title: "t", description: "d", default: 1, examples: [1], type: "integer" },
  { type: "object", properties: { x: { $ref: "#/definitions/p" } }, required: ["x"], definitions: { p: obj({ n: int }) } },
];

// [schema, the keyword the error must name, the path it must name]
export const refused = [
  [obj({ email: { type: "string", pattern: "a+" } }), "pattern", "$.email"],
  [obj({ when: { type: "string", format: "date" } }), "format", "$.when"],
  [{ not: { type: "null" } }, "not", "$"],
  [obj({ x: { allOf: [str] } }), "allOf", "$.x"],
  [obj({ n: { type: "integer", multipleOf: 5 } }), "multipleOf", "$.n"],
  [obj({ tags: { type: "array", items: str, uniqueItems: true } }), "uniqueItems", "$.tags"],
  [{ type: "object", patternProperties: { "^a": str } }, "patternProperties", "$"],
  [obj({ m: { type: "object", additionalProperties: int } }), "additionalProperties", "$.m"],
  [obj({ p: { type: "array", prefixItems: [int] } }), "prefixItems", "$.p"],
  [obj({ u: { oneOf: [num, int] } }), "oneOf", "$.u"],
  [{ $ref: "#/$defs/node", $defs: { node: obj({ next: { $ref: "#/$defs/node" } }, []) } }, "$ref", "$"],
  [{ type: "object", properties: { next: { $ref: "#" } } }, "$ref", "$.next"],
  [obj({ e: { enum: [] } }), "enum", "$.e"],
  [obj({ a: { type: "array", items: int, minItems: 3, maxItems: 2 } }), "minItems", "$.a"],
  [obj({ s: { type: "string", minLength: 3, maxLength: 2 } }), "minLength", "$.s"],
  [obj({ r: { type: "integer", minimum: 3, maximum: 2 } }), "minimum", "$.r"],
  [{ type: "object", properties: { a: str }, required: ["b"] }, "required", "$"],
  [obj({ list: { type: "array", items: obj({ x: { type: "string", pattern: "x" } }) } }), "pattern", "$.list[].x"],
];
