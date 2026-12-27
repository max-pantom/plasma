import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const chrome = process.env.VEIN_CHROMIUM ?? join(homedir(),
  'Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64',
  'Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing');
const model = process.env.VEIN_GGUF ?? join(homedir(),
  'Desktop/code/plasma/data/models/qwen2.5-0.5b-instruct-q4_0.gguf');
const profile = await mkdtemp(join(tmpdir(), 'vein-chromium-'));
const page = new URL('./index.html', import.meta.url).href;
const child = spawn(chrome, [
  '--headless', '--enable-unsafe-webgpu', '--disable-software-rasterizer',
  '--allow-file-access-from-files', '--remote-debugging-port=0',
  `--user-data-dir=${profile}`, page,
], { stdio: ['ignore', 'ignore', 'pipe'] });
let browserLog = '';
child.stderr.on('data', chunk => { browserLog = (browserLog + chunk).slice(-6000); });
let socket;
let childError;
child.on('error', error => { childError = error; });
const pause = () => new Promise(resolve => setTimeout(resolve, 100));
try {
  let tabs;
  for (let i = 0; i < 150; i++) {
    if (childError || child.exitCode !== null) throw childError ?? Error(browserLog);
    try {
      const port = (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0];
      tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      if (tabs.some(tab => tab.url === page)) break;
    } catch {}
    await pause();
  }
  const target = tabs?.find(tab => tab.url === page);
  if (!target) throw Error(`Chromium page unavailable\n${browserLog}`);
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', reject, { once: true });
  });
  let id = 0;
  const pending = new Map();
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    const callback = pending.get(message.id);
    if (callback) {
      pending.delete(message.id);
      callback(message);
    }
    if (message.method === 'Runtime.consoleAPICalled') {
      console.log(...message.params.args.map(arg => arg.value ?? arg.description));
    }
  };
  function call(method, params = {}) {
    return new Promise((resolve, reject) => {
      pending.set(++id, message => message.error ? reject(Error(message.error.message)) : resolve(message.result));
      socket.send(JSON.stringify({ id, method, params }));
    });
  }
  const watchdog = setTimeout(() => {
    console.error('Vein test timed out', browserLog);
    child.kill('SIGKILL');
    process.exitCode = 1;
  }, 240_000);
  socket.onclose = () => {
    for (const callback of pending.values()) callback({ error: { message: 'Chromium disconnected' } });
    pending.clear();
  };
  try {
    const version = await call('Browser.getVersion');
    console.log(version.product);
    await call('Runtime.enable');
    let ready = false;
    for (let i = 0; i < 100; i++) {
      const { result } = await call('Runtime.evaluate', { expression: "typeof runVein === 'function'" });
      if (result.value) { ready = true; break; }
      await pause();
    }
    if (!ready) throw Error('Vein browser test module did not load');
    const { root } = await call('DOM.getDocument');
    const { nodeId } = await call('DOM.querySelector', { nodeId: root.nodeId, selector: '#gguf' });
    await call('DOM.setFileInputFiles', { nodeId, files: [resolve(model)] });
    const result = await call('Runtime.evaluate', {
      expression: `runVein(${JSON.stringify({ timing: process.argv.includes('--timing') })})`,
      awaitPromise: true, returnByValue: true,
    });
    if (result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
  } finally {
    clearTimeout(watchdog);
  }
} finally {
  socket?.close();
  if (child.pid && child.exitCode === null && child.signalCode === null) {
    child.kill();
    await new Promise(resolve => child.once('exit', resolve));
  }
  await rm(profile, { recursive: true, force: true });
}
