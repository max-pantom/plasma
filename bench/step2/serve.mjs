#!/usr/bin/env node
// Keeps the harness server up for runs by hand (Safari). node bench/step2/serve.mjs [port]
import { startServer } from "./lib/server.mjs";

const s = await startServer({ port: Number(process.argv[2] || 8790) });
console.log(`open ${s.origin}/repo/bench/step2/web/bench.html  (Ctrl-C to stop)`);
