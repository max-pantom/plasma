const { chromium } = require('playwright-core')
const http = require('node:http')
const fs = require('node:fs')
const path = require('node:path')
const root = path.resolve(__dirname, '../..')
const server = http.createServer((req, res) => {
  const file = path.resolve(root, '.' + req.url)
  if (
    !file.startsWith(root + '/') ||
    !fs.statSync(file, { throwIfNoEntry: false })?.isFile()
  )
    return res.writeHead(404).end()
  res.setHeader(
    'Content-Type',
    file.endsWith('.html')
      ? 'text/html'
      : file.endsWith('.js')
        ? 'text/javascript'
        : 'application/octet-stream',
  )
  fs.createReadStream(file).pipe(res)
})
server.listen(0, '127.0.0.1', async () => {
  let browser
  try {
    browser = await chromium.launch({
      executablePath: chromium
        .executablePath()
        .replace(/chromium-\d+/, 'chromium-1254'),
      args: ['--enable-unsafe-webgpu', '--enable-gpu'],
    })
    console.log(browser.version())
    const page = await browser.newPage()
    page.on('pageerror', console.error)
    await page.goto(
      'http://127.0.0.1:' +
        server.address().port +
        (process.argv[2] || '/spikes/spike-2a/index.html'),
    )
    console.log(JSON.stringify(await page.evaluate(() => window.result)))
  } finally {
    await browser?.close()
    server.close()
  }
})
