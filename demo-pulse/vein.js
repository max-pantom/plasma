// The Vein page: the shared behaviour, plus the kernel list read from the manifest.
import "./site.js";

const KINDS = {
  embedding: "looks up the vectors for the input tokens", rmsnorm: "rescales each row",
  rope: "adds position to Q and K, and stores K and V", attention: "attention over the KV-cache",
  bias: "adds a bias", swiglu: "the activation inside the two-layer network", residual: "adds a layer's input back",
  select: "picks the highest scoring tokens",
};
function row(k) {
  const [family] = k.name.split("_");
  let what = KINDS[family] || "";
  if (family === "matmul") {
    what = `${/q(\d)/.exec(k.name)?.[1]}-bit matrix multiply` +
      (k.name.includes("prefill") ? ", reading a prompt" : k.name.includes("decode") ? ", generating a token" : "") +
      (k.name.includes("swiglu") ? ", with SwiGLU" : "");
  }
  const tr = document.createElement("tr");
  for (const text of [k.id, k.name, what, (k.requires || []).join(", ") || "–"]) tr.append(Object.assign(document.createElement("td"), { textContent: text }));
  return tr;
}
try {
  const kernels = await (await fetch("vein/kernels/manifest.json")).json();
  document.querySelector("#kernels tbody").replaceChildren(...kernels.map(row));
} catch { /* the list ships with the built site */ }
