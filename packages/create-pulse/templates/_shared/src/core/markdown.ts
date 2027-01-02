// A small Markdown renderer for model output. Model output is untrusted: this file only
// creates elements itself and puts model text in text nodes. It never parses HTML.

type Block = { raw: string } & (
  | { type: "code"; lang: string; text: string }
  | { type: "heading" | "paragraph" | "quote"; text: string }
  | { type: "rule" }
  | { type: "list"; items: Item[] }
  | { type: "table"; head: string[]; rows: string[][] }
);
type Item = { depth: number; ordered: boolean; start: number; text: string };
type Options = { copy(text: string, button: HTMLButtonElement): void };
type Rendered = HTMLElement & { mdRaw?: string };

const el = <K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([^`]*)$/;
const HEADING = /^ {0,3}(#{1,6})\s+(.*)$/;
const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const QUOTE = /^ {0,3}>\s?(.*)$/;
const TABLE_RULE = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

/** Splits source into top-level blocks, each with the exact source it came from. */
function blocks(source: string): Block[] {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const out: Block[] = [];
  let i = 0;
  const push = (block: object, from: number) => out.push({ ...block, raw: lines.slice(from, i).join("\n") } as Block);
  const starts = (line: string) => FENCE.test(line) || HEADING.test(line) || RULE.test(line) || ITEM.test(line) || QUOTE.test(line);
  while (i < lines.length) {
    const from = i;
    const line = lines[i];
    let m;
    if (!line.trim()) { i++; continue; }
    if ((m = FENCE.exec(line))) {
      const fence = m[1];
      const body: string[] = [];
      for (i++; i < lines.length; i++) {
        const t = lines[i].trim();
        if (t.startsWith(fence) && t === fence[0].repeat(t.length)) { i++; break; }
        body.push(lines[i]);
      }
      push({ type: "code", lang: m[2].trim().split(/\s+/)[0].slice(0, 24), text: body.join("\n") }, from);
    } else if ((m = HEADING.exec(line))) {
      i++;
      push({ type: "heading", text: m[2] }, from);
    } else if (RULE.test(line)) {
      i++;
      push({ type: "rule" }, from);
    } else if (ITEM.test(line)) {
      const items: Item[] = [];
      while (i < lines.length) {
        const item = ITEM.exec(lines[i]);
        if (item) items.push({ depth: Math.min(3, item[1].length >> 1), ordered: /\d/.test(item[2]), start: parseInt(item[2], 10), text: item[3] });
        else if (lines[i].trim() && /^\s{2,}/.test(lines[i]) && !FENCE.test(lines[i].trim())) items.at(-1)!.text += "\n" + lines[i].trim();
        else if (!lines[i].trim() && ITEM.test(lines[i + 1] ?? "")) { /* loose list */ }
        else break;
        i++;
      }
      push({ type: "list", items }, from);
    } else if (QUOTE.test(line)) {
      const body: string[] = [];
      while (i < lines.length && (m = QUOTE.exec(lines[i]))) { body.push(m[1]); i++; }
      push({ type: "quote", text: body.join("\n") }, from);
    } else if (line.includes("|") && TABLE_RULE.test(lines[i + 1] ?? "")) {
      const cells = (row: string) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const head = cells(line);
      const rows: string[][] = [];
      for (i += 2; i < lines.length && lines[i].includes("|") && lines[i].trim(); i++) rows.push(cells(lines[i]));
      push({ type: "table", head, rows }, from);
    } else {
      const body: string[] = [];
      while (i < lines.length && lines[i].trim() && (!body.length || !starts(lines[i]))) body.push(lines[i++]);
      push({ type: "paragraph", text: body.join("\n") }, from);
    }
  }
  return out;
}

// Code spans, bold, italic, links. Everything else stays literal text.
const INLINE = /(`+)([^`]|[^`][\s\S]{0,2000}?[^`])\1(?!`)|\*\*(?=\S)([\s\S]{0,800}?\S)\*\*|\*(?=[^\s*])([^*\n]{0,400}?[^\s*])\*|\[([^\]\n]{1,300})\]\(([^()\s]{1,2000})\)|(https?:\/\/[^\s<>()\[\]"'`]{1,2000}[^\s<>()\[\]"'`.,;:!?])/g;

function link(href: string, label: string) {
  let url: URL;
  try { url = new URL(href); } catch { return null; }
  if (url.protocol !== "https:" && url.protocol !== "http:") return null;
  const a = el("a");
  a.href = url.href;
  a.target = "_blank";
  a.rel = "noopener noreferrer nofollow";
  a.title = url.href; // the label is the model's; show where it really goes
  a.textContent = label;
  return a;
}

function inline(parent: HTMLElement, text: string, depth = 0) {
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    let node: HTMLElement | null = null;
    if (m[1]) node = el("code", "", m[2]);
    else if (m[3] !== undefined || m[4] !== undefined) {
      node = el(m[3] !== undefined ? "strong" : "em");
      if (depth < 3) inline(node, m[3] ?? m[4], depth + 1);
      else node.textContent = m[3] ?? m[4];
    } else if (m[5] !== undefined) node = link(m[6], m[5]);
    else node = link(m[7], m[7]);
    if (!node) continue;
    parent.append(text.slice(last, m.index), node);
    last = m.index! + m[0].length;
  }
  parent.append(text.slice(last));
}

function render(block: Block, options: Options): Rendered {
  switch (block.type) {
    case "code": {
      const wrap = el("div", "code");
      const bar = el("div", "code-bar");
      bar.append(el("span", "code-lang", block.lang || "code"));
      const copy = el("button", "btn sm", "Copy");
      copy.type = "button";
      copy.setAttribute("aria-label", "Copy code");
      copy.addEventListener("click", () => options.copy(block.text, copy));
      bar.append(copy);
      const pre = el("pre");
      pre.tabIndex = 0;
      pre.setAttribute("aria-label", `${block.lang || "Code"} block`);
      pre.append(el("code", "", block.text));
      wrap.append(bar, pre);
      return wrap;
    }
    case "heading": {
      // Model headings sit under the page's own, so they are not real h1/h2.
      const node = el("p", "md-h");
      inline(node, block.text);
      return node;
    }
    case "rule": return el("hr");
    case "quote": {
      const node = el("blockquote");
      inline(node, block.text);
      return node;
    }
    case "list": {
      const newList = (item: Item): HTMLUListElement | HTMLOListElement => {
        const list = el(item.ordered ? "ol" : "ul") as HTMLOListElement;
        if (item.ordered && item.start > 1) list.start = item.start;
        return list;
      };
      const stack = [{ depth: block.items[0].depth, list: newList(block.items[0]) }];
      const root = stack[0].list;
      for (const item of block.items) {
        while (stack.length > 1 && item.depth < stack.at(-1)!.depth) stack.pop();
        if (item.depth > stack.at(-1)!.depth && stack.at(-1)!.list.lastElementChild) {
          const list = newList(item);
          stack.at(-1)!.list.lastElementChild!.append(list);
          stack.push({ depth: item.depth, list });
        }
        const li = el("li");
        inline(li, item.text);
        stack.at(-1)!.list.append(li);
      }
      return root;
    }
    case "table": {
      const scroll = el("div", "table-scroll");
      scroll.tabIndex = 0;
      const table = el("table");
      const row = (cells: string[], tag: "th" | "td") => {
        const tr = el("tr");
        for (const c of cells) { const td = el(tag); inline(td, c); tr.append(td); }
        return tr;
      };
      const head = el("thead");
      head.append(row(block.head, "th"));
      const body = el("tbody");
      body.append(...block.rows.map((r) => row(r, "td")));
      table.append(head, body);
      scroll.append(table);
      return scroll;
    }
    default: {
      const node = el("p");
      inline(node, block.text);
      return node;
    }
  }
}

/** Renders `source` into `target`, keeping the blocks that have not changed (streaming). */
export function renderMarkdown(target: HTMLElement, source: string, options: Options) {
  const next = blocks(source);
  for (let i = 0; i < next.length; i++) {
    const old = target.children[i] as Rendered | undefined;
    if (old && old.mdRaw === next[i].raw) continue;
    const node = render(next[i], options);
    node.mdRaw = next[i].raw;
    if (old) {
      const scrolled = old.querySelector("pre");
      old.replaceWith(node);
      const pre = scrolled && node.querySelector("pre");
      if (pre) { pre.scrollTop = scrolled.scrollTop; pre.scrollLeft = scrolled.scrollLeft; }
    } else target.append(node);
  }
  while (target.children.length > next.length) target.lastElementChild!.remove();
}
