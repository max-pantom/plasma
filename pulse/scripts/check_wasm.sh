#!/bin/sh
# Builds the pulse library (everything but the CLI) for wasm32-unknown-unknown, and, given a model, runs it in Node:
#   pulse/scripts/check_wasm.sh [MODEL.gguf]
# A throwaway workspace in a temp directory holds a package that exports one function using the whole public API, so that the
# code is really compiled for wasm (a library without exports would be dropped).
set -e
root=$(cd "$(dirname "$0")/../.." && pwd)
. "$root/scripts/env.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/pulse" "$tmp/check/src"
cp -R "$root/pulse/src" "$root/pulse/package.blood" "$tmp/pulse/"
cp "$root/package.lock" "$tmp/"
printf 'Workspace {\n    members: ["pulse", "check"]\n    toolchain: "0.0.23"\n}\n' > "$tmp/workspace.blood"
cat > "$tmp/check/package.blood" <<'PKG'
Package {
    name: "pulse_check"
    version: "0.1.0"
    deps: [Dep { name: "pulse", source: .Path { path: "../pulse" } }]
    ffi: Ffi { symbols: ["pulse_wasm_check"] }
}
PKG
cat > "$tmp/check/src/check.blood" <<'BLOOD'
namespace pulse_check

/// Parses a growing prefix, streams `file` in 1 MiB chunks into the CPU reference, evaluates `ids` and returns the greedy
/// next token; out[0] receives the pieces count. 4294967295 on any failure.
@export("pulse_wasm_check")
pub fn pulse_wasm_check(file: [u8], ids: [u32], mut out: [u32]) -> u32 {
    provide { std.tasks.PoolTasks } {
        try {
            run(file, ids, mut out)?
        } catch {
            pulse.PulseError { msg } => { 4294967295u32 }
        }
    }
}

fn run(file: [u8], ids: [u32], mut out: [u32]) -> u32 needs { std.tasks.Tasks } fails { pulse.PulseError } {
    let have: u64 = 4096
    let g: pulse.Gguf = loop {
        let n: u64 = if have > file.len() { file.len() } else { have }
        if pulse.parse_gguf(file[0..n], file.len(), false)? is .Some(g) { break g }
        have = have * 2
    }
    let plan: pulse.Plan = pulse.Plan.new(g, 64, 16)?
    let cpu: pulse.Cpu = pulse.Cpu.new(g, move plan)
    let st: pulse.TensorStream = pulse.TensorStream.new(g, 0)?
    let pieces: Vec<pulse.Piece> = []
    let at: u64 = 0
    let count: u64 = 0
    while at < file.len() && !st.complete() {
        let end: u64 = if file.len() - at < 1048576 { file.len() } else { at + 1048576 }
        st.push(file[at..end], mut pieces)?
        for i in 0..pieces.len() { cpu.write(pieces[i])? }
        count += pieces.len()
        pieces.clear()
        at = end
    }
    cpu.check_loaded()?
    let trace: pulse.Trace = pulse.Trace.off()
    cpu.eval(ids, mut trace)?
    out[0] = count.to_u32()
    cpu.argmax()
}
BLOOD
cd "$tmp"
blood build pulse_check --target wasm32-unknown-unknown --emit cdylib --opt 3 -o "$tmp/pulse_check.wasm"
ls -l "$tmp/pulse_check.wasm" | awk '{print "wasm bytes", $5}'
if [ -n "$1" ]; then
  cat > "$tmp/run.mjs" <<'JS'
import fs from "node:fs";
const [wasmPath, model] = process.argv.slice(2);
const mod = await WebAssembly.compile(fs.readFileSync(wasmPath));
const imports = {};
for (const i of WebAssembly.Module.imports(mod)) (imports[i.module] ??= {})[i.name] = () => { throw new Error("import " + i.name); };
const e = (await WebAssembly.instantiate(mod, imports)).exports;
e.__wasm_call_ctors?.();
const size = fs.statSync(model).size;
const alloc = (n) => { const p = e.blood_alloc(n, 16) >>> 0; if (!p) throw new Error("out of wasm memory"); return p; };
const file = alloc(size);
const fd = fs.openSync(model, "r");
for (let at = 0; at < size; ) at += fs.readSync(fd, new Uint8Array(e.memory.buffer, file + at, Math.min(1 << 24, size - at)), 0, Math.min(1 << 24, size - at), at);
const prompt = [785, 6722, 315, 9625, 374]; // "The capital of France is"
const ids = alloc(prompt.length * 4), out = alloc(4);
new Uint32Array(e.memory.buffer, ids, prompt.length).set(prompt);
const t = performance.now();
const next = e.pulse_wasm_check(file, size, ids, prompt.length, out, 1) >>> 0;
console.log(`pieces ${new Uint32Array(e.memory.buffer, out, 1)[0]} next token ${next} (${((performance.now() - t) / 1000).toFixed(1)} s), wasm memory ${e.memory.buffer.byteLength} bytes`);
if (next !== 12095) { console.error("expected 12095 (\" Paris\")"); process.exit(1); }
JS
  node "$tmp/run.mjs" "$tmp/pulse_check.wasm" "$1"
fi
echo "wasm check ok"
