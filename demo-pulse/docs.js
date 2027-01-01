// The docs page: shared behaviour, plus the model and licence table from the catalogue.
import "./site.js";
import { MODELS } from "./models.js";


const size = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.round(b / 1e6)} MB`);
const link = (href, text) => Object.assign(document.createElement("a"), { href, textContent: text });
document.querySelector("#licence-table tbody").replaceChildren(...MODELS.map((m) => {
  const tr = document.createElement("tr"), name = document.createElement("td");
  name.append(link(m.modelUrl.replace("/resolve/", "/tree/").replace(/\/[^/]+$/, ""), m.name));
  const bytes = Object.assign(document.createElement("td"), { textContent: (m.status === "ready" ? "" : "about ") + size(m.downloadBytes) });
  const licence = document.createElement("td");
  licence.append(link(m.licenceUrl, m.licence));
  tr.append(name, bytes, licence);
  return tr;
}));
