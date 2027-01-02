// The schema matcher, without a GPU: what it accepts, what it refuses, and that a refused push changes nothing.
import assert from "node:assert/strict";
import { test } from "node:test";
import { jsonMatcher } from "../../../pulse-wasm/js/json.ts";

const bytes = (text: string) => new TextEncoder().encode(text);
const accepts = (schema: unknown, text: string) => {
  const matcher = jsonMatcher(schema);
  return matcher.push(bytes(text)) && matcher.complete;
};
const person = {
  type: "object",
  properties: { name: { type: "string", maxLength: 3 }, age: { type: "integer", minimum: 0, maximum: 130 } },
  required: ["name"],
};

test("accepts only compact JSON that matches", () => {
  assert.ok(accepts(person, '{"name":"Ada","age":36}'));
  assert.ok(accepts(person, '{"name":"Ada"}'));
  for (const text of ['{"age":36}', '{"name":"Adam"}', '{"name":"Ada","age":131}', '{"name":"Ada","x":1}', '{ "name":"Ada"}']) {
    assert.ok(!accepts(person, text), text);
  }
});

test("a refused push changes nothing", () => {
  const matcher = jsonMatcher({ enum: ["yes", "no"] });
  assert.ok(matcher.push(bytes('"y')));
  assert.ok(!matcher.push(bytes("o")));
  assert.ok(matcher.push(bytes('es"')));
  assert.ok(matcher.closed);
});

test("refuses what it cannot enforce, naming the keyword and the path", () => {
  const cases: [unknown, RegExp][] = [
    [{ type: "object", properties: { email: { type: "string", pattern: "@" } } }, /unsupported "pattern" at \$\.email/],
    [{ type: "array", items: [{ type: "string" }] }, /unsupported "items" at \$\./],
    [{ type: "integer", minimum: 3, maximum: 2 }, /unsupported "minimum" at \$\./],
  ];
  for (const [schema, message] of cases) assert.throws(() => jsonMatcher(schema), { name: "PulseSchemaError", message });
});
