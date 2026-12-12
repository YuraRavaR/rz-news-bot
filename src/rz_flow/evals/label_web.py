"""The labeller in a browser: ``rz-flow-eval label --web``.

A page on 127.0.0.1 shows the cases one at a time with what the terminal labeller
shows (blind: no AI answer), takes the same answers (y/n/u, then y/n for an event,
then the dates) and appends each one to ``evals/labels.jsonl`` at once through the
same ``Label`` rules. A case can be opened again and relabelled: the later line wins.
"""

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from pydantic import ValidationError

from rz_flow.evals.labels import Label, append_label, read_labels, texts_to_show
from rz_flow.evals.models import EvalCase

DEFAULT_PORT = 8055


def _page_data(cases: list[EvalCase], labels: dict[str, Label]) -> str:
    data = {
        "cases": [
            {
                "id": case.id,
                "url": case.url,
                "category": case.category.value,
                "title": case.title_pl,
                "judged": case.judged_at.date().isoformat(),
                "texts": texts_to_show(case),
            }
            for case in cases
        ],
        "labels": {case_id: label.model_dump(mode="json") for case_id, label in labels.items()},
    }
    # "<" escaped, so no site text can close the script element it sits in
    return json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")


def render_page(cases: list[EvalCase], labels: dict[str, Label]) -> str:
    """The whole labelling page, the cases and the labels so far embedded in it."""
    return _PAGE.replace("__DATA__", _page_data(cases, labels))


def make_server(
    cases: list[EvalCase], labels_path: Path, *, host: str = "127.0.0.1", port: int = DEFAULT_PORT
) -> HTTPServer:
    """A server for the labelling page (``GET /``) and its answers (``POST /labels``).
    One request at a time, so appends never interleave.
    """
    case_ids = {case.id for case in cases}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/":
                self._send(HTTPStatus.NOT_FOUND, "text/plain", "Not found")
                return
            page = render_page(cases, read_labels(labels_path))
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", page)

        def do_POST(self) -> None:
            if self.path != "/labels":
                self._send(HTTPStatus.NOT_FOUND, "text/plain", "Not found")
                return
            # Only JSON: a cross-site form post cannot set this type without a
            # preflight, which this server never answers
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                self._send(HTTPStatus.BAD_REQUEST, "text/plain", "Expected application/json")
                return
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                label = Label.model_validate_json(body)
            except ValidationError as exc:
                message = "; ".join(str(error["msg"]) for error in exc.errors())
                self._send(HTTPStatus.BAD_REQUEST, "text/plain", message)
                return
            if label.id not in case_ids:
                self._send(HTTPStatus.BAD_REQUEST, "text/plain", f"{label.id} is not in the set")
                return
            append_label(labels_path, label)
            self._send(HTTPStatus.OK, "application/json", label.model_dump_json())

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Quiet: the terminal shows only where the page is."""

        def _send(self, status: HTTPStatus, content_type: str, body: str) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

    return HTTPServer((host, port), Handler)


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rz-Flow eval set: labelling</title>
<style>
  :root {
    --ink: #1d2125; --muted: #6b7280; --line: #e5e7eb; --bg: #fafaf9; --card: #fff;
    --yes: #15803d; --no: #475569; --unsure: #b45309; --event: #1d4ed8; --empty: #d6d3d1;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font: 17px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  header {
    position: sticky; top: 0; z-index: 2; background: var(--bg);
    border-bottom: 1px solid var(--line); padding: 10px 20px;
  }
  .bar { max-width: 760px; margin: 0 auto; }
  .progress { display: flex; justify-content: space-between; font-size: 14px; color: var(--muted); }
  .dots { display: flex; flex-wrap: wrap; gap: 3px; margin-top: 6px; }
  .dot {
    width: 11px; height: 11px; border-radius: 2px; background: var(--empty);
    border: 0; padding: 0; cursor: pointer;
  }
  .dot.yes { background: var(--yes); } .dot.no { background: var(--no); }
  .dot.unsure { background: var(--unsure); }
  .dot.current { outline: 2px solid var(--ink); outline-offset: 1px; }
  main { max-width: 760px; margin: 0 auto; padding: 20px 20px 260px; }
  .meta { font-size: 14px; color: var(--muted); }
  .meta b { color: var(--ink); font-weight: 600; }
  h1 { font-size: 26px; line-height: 1.3; margin: 6px 0 4px; }
  .link { font-size: 14px; }
  .text { white-space: pre-wrap; margin: 18px 0 0; }
  .text + .text { border-top: 1px dashed var(--line); padding-top: 18px; }
  .done { text-align: center; padding: 60px 0; font-size: 20px; }
  footer {
    position: fixed; bottom: 0; left: 0; right: 0; z-index: 2;
    background: var(--card); border-top: 1px solid var(--line);
    box-shadow: 0 -4px 16px rgb(0 0 0 / 5%); padding: 14px 20px;
  }
  .panel { max-width: 760px; margin: 0 auto; display: grid; gap: 10px; }
  .row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .row > span:first-child { width: 150px; font-weight: 600; }
  .row.off { opacity: .35; pointer-events: none; }
  button.answer {
    font: inherit; font-size: 15px; padding: 6px 14px; border-radius: 6px; cursor: pointer;
    border: 1px solid var(--line); background: var(--card); color: var(--ink);
  }
  button.answer kbd {
    font: 12px ui-monospace, monospace; color: var(--muted);
    border: 1px solid var(--line); border-radius: 3px; padding: 0 4px; margin-right: 6px;
  }
  button.answer.on { color: #fff; border-color: transparent; }
  button.answer.on kbd { color: #fff; border-color: rgb(255 255 255 / 50%); }
  button[data-worth="yes"].on { background: var(--yes); }
  button[data-worth="no"].on { background: var(--no); }
  button[data-worth="unsure"].on { background: var(--unsure); }
  button[data-event].on { background: var(--event); }
  input[type="date"] { font: inherit; font-size: 15px; padding: 4px 8px; }
  .hint { font-size: 13px; color: var(--muted); }
  .error { color: #b91c1c; font-size: 14px; }
  .saved { color: var(--yes); font-size: 14px; }
</style>
</head>
<body>
<header><div class="bar">
  <div class="progress"><span id="position"></span><span id="count"></span></div>
  <div class="dots" id="dots"></div>
</div></header>
<main id="case"></main>
<footer><div class="panel">
  <div class="row" id="worth-row"><span>Worth posting?</span>
    <button class="answer" data-worth="yes"><kbd>y</kbd>Yes</button>
    <button class="answer" data-worth="no"><kbd>n</kbd>No</button>
    <button class="answer" data-worth="unsure"><kbd>u</kbd>Unsure</button>
  </div>
  <div class="row" id="event-row"><span>Is it an event?</span>
    <button class="answer" data-event="yes"><kbd>y</kbd>Yes</button>
    <button class="answer" data-event="no"><kbd>n</kbd>No</button>
  </div>
  <div class="row" id="dates-row"><span>Dates</span>
    <label>First day <input type="date" id="start"></label>
    <label>Last day <input type="date" id="end"></label>
    <button class="answer" id="save"><kbd>↵</kbd>Save</button>
  </div>
  <div class="hint">
    Leave the first day empty when the event has no date, the last day when it is one day.
    <kbd>←</kbd> <kbd>→</kbd> move between cases, <kbd>Esc</kbd> starts the answer again.
    <span id="status"></span>
  </div>
</div></footer>

<script id="data" type="application/json">__DATA__</script>
<script>
const { cases, labels } = JSON.parse(document.getElementById("data").textContent);
const $ = (id) => document.getElementById(id);
let index = 0;
let draft = {};
let step = "worth";

function firstUnlabelled(from) {
  for (let k = 0; k < cases.length; k++) {
    const j = (from + k) % cases.length;
    if (!labels[cases[j].id]) return j;
  }
  return -1;
}

function weekday(iso) {
  return new Date(iso + "T12:00:00").toLocaleDateString("en-GB", { weekday: "short" });
}

function el(tag, attrs, text) {
  const node = document.createElement(tag);
  Object.assign(node, attrs);
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderDots() {
  const dots = $("dots");
  dots.replaceChildren();
  cases.forEach((c, j) => {
    const label = labels[c.id];
    const dot = el("button", { className: "dot", title: `${j + 1}. ${c.title}` });
    if (label) dot.classList.add(label.worth);
    if (j === index) dot.classList.add("current");
    dot.onclick = () => show(j);
    dots.append(dot);
  });
  const done = Object.keys(labels).filter((id) => cases.some((c) => c.id === id)).length;
  $("count").textContent = `${done} of ${cases.length} labelled`;
}

function renderCase() {
  const c = cases[index];
  const main = $("case");
  main.replaceChildren();
  $("position").textContent = `Case ${index + 1} of ${cases.length}`;
  const meta = el("div", { className: "meta" });
  meta.append(
    el("b", {}, c.id),
    ` · judged ${c.judged} (${weekday(c.judged)}), relative dates count from it`,
    ` · ${c.category}`,
  );
  const link = el("a", { href: c.url, target: "_blank", rel: "noopener", className: "link" },
    "Open the article ↗");
  main.append(meta, el("h1", {}, c.title), link);
  for (const text of c.texts) main.append(el("p", { className: "text" }, text));
  window.scrollTo(0, 0);
}

function renderPanel() {
  for (const b of document.querySelectorAll("[data-worth]")) {
    b.classList.toggle("on", draft.worth === b.dataset.worth);
  }
  for (const b of document.querySelectorAll("[data-event]")) {
    const on = draft.is_event !== undefined && (b.dataset.event === "yes") === draft.is_event;
    b.classList.toggle("on", on);
  }
  $("event-row").classList.toggle("off", step === "worth");
  $("dates-row").classList.toggle("off", step !== "dates");
}

function status(text, kind) {
  const node = $("status");
  node.textContent = text;
  node.className = kind || "";
}

function startAnswer() {
  draft = {};
  step = "worth";
  $("start").value = "";
  $("end").value = "";
  document.activeElement?.blur();
  renderPanel();
}

function show(j) {
  index = j;
  renderCase();
  renderDots();
  const label = labels[cases[index].id];
  startAnswer();
  if (label) {
    draft = { worth: label.worth, is_event: label.is_event };
    $("start").value = label.event_start || "";
    $("end").value = label.event_end || "";
    renderPanel();
    const event = label.is_event ? ", event" : "";
    status(`Labelled: ${label.worth}${event}. Answer again to change it.`);
  } else {
    status("");
  }
}

function chooseWorth(worth) {
  draft = { worth };
  step = "event";
  renderPanel();
}

function chooseEvent(isEvent) {
  draft.is_event = isEvent;
  if (!isEvent) {
    save();
    return;
  }
  step = "dates";
  renderPanel();
  $("start").focus();
}

async function save() {
  const label = { id: cases[index].id, worth: draft.worth, is_event: draft.is_event };
  if (draft.is_event) {
    label.event_start = $("start").value || null;
    label.event_end = $("end").value || null;
  }
  const response = await fetch("/labels", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(label),
  });
  if (!response.ok) {
    status(`Not saved: ${await response.text()}`, "error");
    return;
  }
  labels[label.id] = await response.json();
  const next = firstUnlabelled(index + 1);
  if (next === -1) {
    renderDots();
    startAnswer();
    $("case").replaceChildren(el("div", { className: "done" },
      `All ${cases.length} cases labelled. Stop the server with Ctrl+C in the terminal.`));
    return;
  }
  const saved = index + 1;
  show(next);
  status(`Saved case ${saved}.`, "saved");
}

document.addEventListener("click", (event) => {
  const button = event.target.closest("button.answer");
  if (!button) return;
  if (button.dataset.worth) chooseWorth(button.dataset.worth);
  else if (button.dataset.event && step !== "worth") chooseEvent(button.dataset.event === "yes");
  else if (button.id === "save" && step === "dates") save();
});

document.addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const key = event.key;
  if (key === "Escape") { startAnswer(); return; }
  if (event.target.tagName === "INPUT") {
    if (key === "Enter" && step === "dates") { event.preventDefault(); save(); }
    return;
  }
  if (key === "ArrowLeft" && index > 0) show(index - 1);
  else if (key === "ArrowRight" && index < cases.length - 1) show(index + 1);
  else if (key === "Enter" && step === "dates") save();
  else if (step === "worth" && key === "y") chooseWorth("yes");
  else if (step === "worth" && key === "n") chooseWorth("no");
  else if (step === "worth" && key === "u") chooseWorth("unsure");
  else if (step === "event" && key === "y") chooseEvent(true);
  else if (step === "event" && key === "n") chooseEvent(false);
  else return;
  event.preventDefault();
});

const first = firstUnlabelled(0);
show(first === -1 ? 0 : first);
</script>
</body>
</html>
"""
