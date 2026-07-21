#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local visual editor for YOLO-style box/keypoint labels."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import shutil
import sys
from http import HTTPStatus
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "Dataset"
IMAGE_DIR = DATASET_DIR / "images"
LABEL_DIR = DATASET_DIR / "labels"
TRASH_DIR = ROOT / "Trash"
CONFIG_PATH = ROOT / "label_config.json"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
RECORD_CACHE = {"signature": None, "records": None}

DEFAULT_CONFIG = {
    "classes": {
        "0": {"name": "車道線", "color": "#00a7ff"},
        "1": {"name": "車子", "color": "#ffb000"},
    },
    "defaults": {
        "autosave": True,
        "newClass": 0,
        "keypointVisibility": 1,
        "lineKeypointCount": 15,
        "keypoints": [],
    },
}


def natural_key(text: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def read_json_body(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", "0") or "0")
    raw = handler.rfile.read(length).decode("utf-8") if length else "{}"
    return json.loads(raw or "{}")


def image_path_for_stem(stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        path = IMAGE_DIR / f"{stem}{ext}"
        if path.exists():
            return path
    return None


def label_path_for_stem(stem: str) -> Path:
    return LABEL_DIR / f"{stem}.txt"


def safe_stem(stem: str) -> str:
    candidate = Path(stem).name
    if not candidate or candidate != stem or candidate in {".", ".."}:
        raise ValueError("Invalid file stem")
    return candidate


def records_signature() -> tuple[int | None, int | None]:
    return (
        IMAGE_DIR.stat().st_mtime_ns if IMAGE_DIR.exists() else None,
        LABEL_DIR.stat().st_mtime_ns if LABEL_DIR.exists() else None,
    )


def invalidate_records_cache() -> None:
    RECORD_CACHE["signature"] = None
    RECORD_CACHE["records"] = None


def list_records() -> list[dict]:
    signature = records_signature()
    if RECORD_CACHE["signature"] == signature and RECORD_CACHE["records"] is not None:
        return RECORD_CACHE["records"]

    stems: set[str] = set()
    if IMAGE_DIR.exists():
        for path in IMAGE_DIR.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                stems.add(path.stem)
    if LABEL_DIR.exists():
        for path in LABEL_DIR.glob("*.txt"):
            if path.is_file():
                stems.add(path.stem)

    records = []
    for stem in sorted(stems, key=natural_key):
        img = image_path_for_stem(stem)
        label = label_path_for_stem(stem)
        image_mtime = int(img.stat().st_mtime) if img else None
        records.append(
            {
                "stem": stem,
                "image": img.name if img else None,
                "imageMtime": image_mtime,
                "label": label.name if label.exists() else None,
                "hasImage": img is not None,
                "hasLabel": label.exists(),
            }
        )
    RECORD_CACHE["signature"] = signature
    RECORD_CACHE["records"] = records
    return records


def parse_label_line(line: str, line_no: int) -> dict:
    tokens = line.strip().split()
    if not tokens:
        return {"line": line_no, "empty": True}
    try:
        cls = int(float(tokens[0]))
        values = [float(value) for value in tokens[1:]]
    except ValueError:
        return {"line": line_no, "error": "Non-numeric token", "raw": line.rstrip("\n")}

    if len(values) < 4:
        return {"line": line_no, "error": "Expected class plus box values", "raw": line.rstrip("\n")}

    keypoint_values = values[4:]
    keypoints = []
    extras = []
    for idx in range(0, len(keypoint_values), 3):
        chunk = keypoint_values[idx : idx + 3]
        if len(chunk) == 3:
            keypoints.append({"x": clamp(chunk[0]), "y": clamp(chunk[1]), "v": int(round(chunk[2]))})
        else:
            extras.extend(chunk)

    return {
        "line": line_no,
        "cls": cls,
        "box": {
            "cx": clamp(values[0]),
            "cy": clamp(values[1]),
            "w": clamp(values[2]),
            "h": clamp(values[3]),
        },
        "keypoints": keypoints,
        "extras": extras,
    }


def read_label(stem: str) -> tuple[list[dict], list[dict]]:
    path = label_path_for_stem(stem)
    if not path.exists():
        return [], []
    objects = []
    errors = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            parsed = parse_label_line(line, line_no)
            if parsed.get("empty"):
                continue
            if "error" in parsed:
                errors.append(parsed)
            else:
                objects.append(parsed)
    return objects, errors


def format_num(value) -> str:
    number = float(value)
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    return f"{number:.6f}".rstrip("0").rstrip(".")


def object_to_line(obj: dict) -> str:
    box = obj.get("box") or {}
    parts = [
        str(int(float(obj.get("cls", 0)))),
        format_num(clamp(float(box.get("cx", 0.0)))),
        format_num(clamp(float(box.get("cy", 0.0)))),
        format_num(clamp(float(box.get("w", 0.0)))),
        format_num(clamp(float(box.get("h", 0.0)))),
    ]
    for kp in obj.get("keypoints") or []:
        parts.extend(
            [
                format_num(clamp(float(kp.get("x", 0.0)))),
                format_num(clamp(float(kp.get("y", 0.0)))),
                str(int(float(kp.get("v", 0)))),
            ]
        )
    return " ".join(parts)


def write_label(stem: str, objects: list[dict]) -> None:
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    path = label_path_for_stem(stem)
    existed = path.exists()
    lines = [object_to_line(obj) for obj in objects]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    if not existed:
        invalidate_records_cache()


def write_image_from_data_url(stem: str, data_url: str) -> Path:
    path = image_path_for_stem(stem)
    if not path:
        raise ValueError("Image not found")
    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("Invalid image data")
    header, encoded = data_url.split(",", 1)
    if not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("Expected base64 image data URL")
    raw = base64.b64decode(encoded, validate=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    invalidate_records_cache()
    return path


def read_config() -> dict:
    if not CONFIG_PATH.exists():
        return DEFAULT_CONFIG
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return DEFAULT_CONFIG
    classes = data.get("classes")
    if not isinstance(classes, dict):
        classes = DEFAULT_CONFIG["classes"]
    defaults = data.get("defaults")
    if not isinstance(defaults, dict):
        defaults = {}
    merged_defaults = {**DEFAULT_CONFIG["defaults"], **defaults}
    if not isinstance(merged_defaults.get("keypoints"), list):
        merged_defaults["keypoints"] = []
    return {"classes": classes, "defaults": merged_defaults}


def write_config(data: dict) -> dict:
    classes = data.get("classes", {})
    cleaned = {}
    for cls_id, item in classes.items():
        try:
            key = str(int(float(cls_id)))
        except (TypeError, ValueError):
            continue
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or f"cls {key}")
        color = str(item.get("color") or "#00a7ff")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            color = "#00a7ff"
        cleaned[key] = {"name": name, "color": color.lower()}
    if not cleaned:
        cleaned = DEFAULT_CONFIG["classes"]

    defaults = data.get("defaults", {})
    if not isinstance(defaults, dict):
        defaults = {}
    try:
        new_class = int(float(defaults.get("newClass", DEFAULT_CONFIG["defaults"]["newClass"])))
    except (TypeError, ValueError):
        new_class = DEFAULT_CONFIG["defaults"]["newClass"]
    try:
        keypoint_visibility = int(float(defaults.get("keypointVisibility", DEFAULT_CONFIG["defaults"]["keypointVisibility"])))
    except (TypeError, ValueError):
        keypoint_visibility = DEFAULT_CONFIG["defaults"]["keypointVisibility"]
    try:
        line_keypoint_count = int(float(defaults.get("lineKeypointCount", DEFAULT_CONFIG["defaults"]["lineKeypointCount"])))
    except (TypeError, ValueError):
        line_keypoint_count = DEFAULT_CONFIG["defaults"]["lineKeypointCount"]

    keypoints = []
    for item in defaults.get("keypoints", []):
        if not isinstance(item, dict):
            continue
        try:
            rx = clamp(float(item.get("rx", 0.5)))
            ry = clamp(float(item.get("ry", 0.5)))
        except (TypeError, ValueError):
            continue
        keypoints.append({"rx": rx, "ry": ry})

    cleaned_defaults = {
        "autosave": bool(defaults.get("autosave", DEFAULT_CONFIG["defaults"]["autosave"])),
        "newClass": new_class,
        "keypointVisibility": max(0, min(2, keypoint_visibility)),
        "lineKeypointCount": max(2, min(200, line_keypoint_count)),
        "keypoints": keypoints,
    }
    result = {"classes": cleaned, "defaults": cleaned_defaults}
    CONFIG_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def unique_trash_path(path: Path, subdir: str) -> Path:
    target_dir = TRASH_DIR / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / path.name
    if not target.exists():
        return target
    idx = 1
    while True:
        candidate = target_dir / f"{path.stem}__{idx}{path.suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def move_to_trash(stem: str) -> list[dict]:
    moved = []
    img = image_path_for_stem(stem)
    label = label_path_for_stem(stem)
    for path, subdir in ((img, "images"), (label if label.exists() else None, "labels")):
        if path and path.exists():
            target = unique_trash_path(path, subdir)
            shutil.move(str(path), str(target))
            moved.append({"from": str(path.relative_to(ROOT)), "to": str(target.relative_to(ROOT))})
    if moved:
        invalidate_records_cache()
    return moved


HTML = r"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Label Editor</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f7fb;
      --panel: #ffffff;
      --line: #d8dee9;
      --text: #1c2430;
      --muted: #657386;
      --accent: #006fd6;
      --danger: #b42318;
      --shadow: 0 10px 24px rgba(31, 45, 61, .10);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      letter-spacing: 0;
    }
    header {
      height: 56px;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 0 16px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
      position: sticky;
      top: 0;
      z-index: 5;
    }
    h1 {
      font-size: 18px;
      margin: 0 12px 0 0;
      white-space: nowrap;
    }
    button, input, select {
      font: inherit;
      border: 1px solid var(--line);
      background: #fff;
      color: var(--text);
      border-radius: 6px;
    }
    button {
      height: 34px;
      padding: 0 10px;
      cursor: pointer;
    }
    button.primary {
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
    }
    button.danger {
      color: #fff;
      background: var(--danger);
      border-color: var(--danger);
    }
    button.toggle-active {
      color: #fff;
      background: #1f7a4d;
      border-color: #1f7a4d;
    }
    button:disabled {
      opacity: .45;
      cursor: default;
    }
    input, select {
      height: 32px;
      padding: 0 8px;
      min-width: 0;
    }
    input[type="number"] {
      width: 88px;
      font-variant-numeric: tabular-nums;
    }
    input[type="color"] {
      width: 44px;
      padding: 2px;
    }
    .status {
      margin-left: auto;
      color: var(--muted);
      font-size: 13px;
      white-space: nowrap;
    }
    main {
      display: grid;
      grid-template-columns: minmax(420px, 1fr) 420px;
      gap: 14px;
      padding: 14px;
      min-height: calc(100vh - 56px);
    }
    .viewer, .side {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      min-width: 0;
    }
    .viewer {
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .viewer-bar {
      display: flex;
      align-items: center;
      gap: 10px;
      min-height: 42px;
      padding: 8px 12px;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
      font-size: 13px;
    }
    .canvas-wrap {
      flex: 1;
      display: block;
      position: relative;
      overflow: hidden;
      background: #111820;
      min-height: 420px;
    }
    canvas {
      display: block;
      position: absolute;
      left: 0;
      top: 0;
      cursor: default;
      transform-origin: top left;
    }
    .side {
      overflow: auto;
      padding: 14px;
    }
    section + section {
      margin-top: 18px;
      padding-top: 18px;
      border-top: 1px solid var(--line);
    }
    h2 {
      font-size: 15px;
      margin: 0 0 10px;
    }
    .row {
      display: flex;
      gap: 8px;
      align-items: center;
      margin: 8px 0;
    }
    .row.wrap { flex-wrap: wrap; }
    .row label {
      color: var(--muted);
      font-size: 13px;
      min-width: 24px;
    }
    .object-list {
      display: grid;
      gap: 6px;
    }
    .object-item {
      display: flex;
      align-items: center;
      gap: 8px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
      cursor: pointer;
      background: #fff;
    }
    .object-item.active {
      border-color: var(--accent);
      box-shadow: inset 0 0 0 1px var(--accent);
    }
    .swatch {
      width: 14px;
      height: 14px;
      border-radius: 50%;
      border: 1px solid rgba(0,0,0,.2);
      flex: 0 0 auto;
    }
    .muted {
      color: var(--muted);
      font-size: 13px;
    }
    .grid2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    .field {
      display: grid;
      gap: 4px;
    }
    .field span {
      color: var(--muted);
      font-size: 12px;
    }
    .field input {
      width: 100%;
    }
    .kps {
      display: grid;
      gap: 6px;
      max-height: 290px;
      overflow: auto;
      padding-right: 4px;
    }
    .kp-row {
      display: grid;
      grid-template-columns: 34px 1fr 1fr 56px;
      gap: 6px;
      align-items: center;
      font-size: 13px;
    }
    .kp-row input { width: 100%; }
    .class-row {
      display: grid;
      grid-template-columns: 54px 1fr 52px 34px;
      gap: 6px;
      align-items: center;
      margin-bottom: 6px;
    }
    .tool-row {
      display: grid;
      grid-template-columns: 1fr 52px 72px 74px;
      gap: 6px;
      align-items: center;
    }
    .icon {
      width: 34px;
      padding: 0;
      text-align: center;
    }
    .warn {
      color: #8a5200;
      background: #fff7e6;
      border: 1px solid #ffd591;
      border-radius: 6px;
      padding: 8px;
      font-size: 13px;
    }
    @media (max-width: 980px) {
      header { flex-wrap: wrap; height: auto; padding: 10px; }
      main { grid-template-columns: 1fr; }
      .side { max-height: none; }
      .status { width: 100%; margin-left: 0; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Label Editor</h1>
    <button id="prevBtn" title="上一筆 (ArrowUp)">↑</button>
    <button id="nextBtn" title="下一筆 (ArrowDown)">↓</button>
    <input id="jumpInput" type="number" min="1" step="1" title="跳到第幾筆">
    <button id="jumpBtn">跳轉</button>
    <button id="undoBtn" title="Ctrl+Z">↶</button>
    <button id="redoBtn" title="Ctrl+Y / Ctrl+Shift+Z">↷</button>
    <button id="saveBtn" class="primary">儲存</button>
    <button id="deleteBtn" class="danger">丟到 Trash</button>
    <span id="status" class="status">載入中</span>
  </header>

  <main>
    <div class="viewer">
      <div class="viewer-bar">
        <strong id="stemText">-</strong>
        <span id="countText"></span>
        <span id="metaText"></span>
      </div>
      <div class="canvas-wrap">
        <canvas id="canvas"></canvas>
      </div>
    </div>

    <aside class="side">
      <section>
        <h2>物件</h2>
        <div class="row">
          <button id="addObjBtn">新增物件</button>
          <button id="lineObjBtn" title="線段標記 (L)">線段標記</button>
          <button id="copyObjBtn">複製物件</button>
          <button id="pasteObjBtn">貼上物件</button>
          <button id="removeObjBtn">移除物件</button>
          <span id="dirtyText" class="muted"></span>
        </div>
        <div id="objectList" class="object-list"></div>
      </section>

      <section>
        <h2>選取物件</h2>
        <div id="editorPanel" class="muted">尚未選取物件。</div>
      </section>

      <section>
        <h2>圖片繪圖</h2>
        <div class="tool-row">
          <select id="imageTool">
            <option value="rect">方形</option>
            <option value="circle">圓形</option>
            <option value="brush">畫筆</option>
          </select>
          <input id="drawColor" type="color" value="#ff0000">
          <input id="drawWidth" type="number" min="1" max="80" step="1" value="8">
          <select id="drawFill">
            <option value="stroke">空心</option>
            <option value="fill">實心</option>
          </select>
        </div>
      </section>

      <section>
        <h2>新增物件設定</h2>
        <div id="defaultPanel"></div>
      </section>

      <section>
        <h2>類別名稱與顏色</h2>
        <div id="classPanel"></div>
        <div class="row">
          <button id="addClassBtn">新增類別</button>
          <button id="saveConfigBtn">儲存設定</button>
        </div>
      </section>

      <section id="errorSection" style="display:none">
        <h2>標籤警告</h2>
        <div id="errorPanel"></div>
      </section>
    </aside>
  </main>

<script>
const canvas = document.getElementById('canvas');
const viewport = canvas.parentElement;
const ctx = canvas.getContext('2d');
const imageLayer = document.createElement('canvas');
const imageLayerCtx = imageLayer.getContext('2d');
const image = new Image();
image.decoding = 'async';
const palette = ['#00a7ff', '#ffb000', '#21a67a', '#d64545', '#8b5cf6', '#00a3a3', '#e85aad', '#718096'];
const state = {
  records: [],
  index: 0,
  item: null,
  objects: [],
  errors: [],
  selected: -1,
  hovered: null,
  pendingKeypointToggle: null,
  config: {classes: {}},
  dirty: false,
  dragging: null,
  panning: null,
  drawMode: {active: false, start: null, current: null},
  lineMode: {active: false, points: [], current: null},
  imageTool: 'rect',
  imageDirty: false,
  imageDrawing: null,
  imageSaveTimer: null,
  zoom: 1,
  panX: 0,
  panY: 0,
  mousePoint: null,
  clipboardObject: null,
  loadToken: 0,
  undoStack: [],
  redoStack: [],
  saveTimer: null,
  saving: false,
  version: 0
};

const $ = (id) => document.getElementById(id);

function setStatus(text) {
  $('status').textContent = text;
}

function setCursor(value) {
  canvas.style.cursor = value;
  viewport.style.cursor = value;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: {'Content-Type': 'application/json'},
    ...options
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function classInfo(cls) {
  const key = String(Number(cls || 0));
  if (!state.config.classes[key]) {
    const idx = Math.abs(Number(key)) % palette.length;
    state.config.classes[key] = {name: `cls ${key}`, color: palette[idx]};
  }
  return state.config.classes[key];
}

function ensureDefaults() {
  if (!state.config.defaults) state.config.defaults = {};
  const defaults = state.config.defaults;
  if (typeof defaults.autosave !== 'boolean') defaults.autosave = true;
  if (!Number.isFinite(Number(defaults.newClass))) defaults.newClass = 0;
  if (!Number.isFinite(Number(defaults.keypointVisibility))) defaults.keypointVisibility = 1;
  if (!Number.isFinite(Number(defaults.lineKeypointCount))) defaults.lineKeypointCount = 15;
  defaults.lineKeypointCount = Math.max(2, Math.min(200, Math.round(Number(defaults.lineKeypointCount))));
  if (!Array.isArray(defaults.keypoints)) defaults.keypoints = [];
  return defaults;
}

function cloneObjects(objects = state.objects) {
  return JSON.parse(JSON.stringify(objects));
}

function snapshot() {
  return {objects: cloneObjects(), selected: state.selected};
}

function remember() {
  state.undoStack.push({kind: 'label', snap: snapshot()});
  if (state.undoStack.length > 100) state.undoStack.shift();
  state.redoStack = [];
}

function rememberImage() {
  if (!imageLayer.width || !imageLayer.height) return;
  state.undoStack.push({
    kind: 'image',
    image: imageLayer.toDataURL(imageMimeType(), 0.95),
  });
  if (state.undoStack.length > 30) state.undoStack.shift();
  state.redoStack = [];
}

function restoreSnapshot(snap) {
  state.objects = cloneObjects(snap.objects);
  state.selected = Math.min(snap.selected, state.objects.length - 1);
  state.hovered = null;
  state.drawMode = {active: false, start: null, current: null};
  state.lineMode = {active: false, points: [], current: null};
}

function restoreImage(entry) {
  const img = new Image();
  img.onload = () => {
    imageLayerCtx.clearRect(0, 0, imageLayer.width, imageLayer.height);
    imageLayerCtx.drawImage(img, 0, 0, imageLayer.width, imageLayer.height);
    state.imageDirty = true;
    scheduleImageAutosave();
    renderAll();
  };
  img.src = entry.image;
}

function undoStep() {
  if (!state.undoStack.length) return;
  const entry = state.undoStack.pop();
  if (entry.kind === 'image') {
    state.redoStack.push({
      kind: 'image',
      image: imageLayer.toDataURL(imageMimeType(), 0.95),
    });
    restoreImage(entry);
    setStatus('已還原圖片繪圖');
    return;
  }
  state.redoStack.push({kind: 'label', snap: snapshot()});
  restoreSnapshot(entry.snap);
  markDirty();
}

function redoStep() {
  if (!state.redoStack.length) return;
  const entry = state.redoStack.pop();
  if (entry.kind === 'image') {
    state.undoStack.push({
      kind: 'image',
      image: imageLayer.toDataURL(imageMimeType(), 0.95),
    });
    restoreImage(entry);
    setStatus('已重做圖片繪圖');
    return;
  }
  state.undoStack.push({kind: 'label', snap: snapshot()});
  restoreSnapshot(entry.snap);
  markDirty();
}

function clearHistory() {
  state.undoStack = [];
  state.redoStack = [];
}

function markDirty(options = {}) {
  state.dirty = true;
  state.version += 1;
  if (options.autosave !== false) scheduleAutosave();
  renderAll();
}

function scheduleAutosave() {
  const defaults = ensureDefaults();
  if (!defaults.autosave || !state.item) return;
  window.clearTimeout(state.saveTimer);
  state.saveTimer = window.setTimeout(() => {
    saveCurrentLabel({silent: true});
  }, 800);
}

async function saveCurrentLabel(options = {}) {
  if (!state.item) return false;
  window.clearTimeout(state.saveTimer);
  const version = state.version;
  const payload = {stem: state.item.stem, objects: cloneObjects()};
  state.saving = true;
  if (!options.silent) setStatus('儲存中');
  renderAll();
  try {
    await api('/api/save', {method: 'POST', body: JSON.stringify(payload)});
    state.item.hasLabel = true;
    if (state.version === version) {
      state.dirty = false;
    } else {
      scheduleAutosave();
    }
    setStatus(`${options.silent ? '自動儲存' : '已儲存'} ${state.item.stem}.txt`);
    return true;
  } catch (error) {
    setStatus(`儲存失敗: ${error.message}`);
    return false;
  } finally {
    state.saving = false;
    renderAll();
  }
}

function scheduleImageAutosave() {
  const defaults = ensureDefaults();
  if (!defaults.autosave || !state.item || !state.imageDirty) return;
  window.clearTimeout(state.imageSaveTimer);
  state.imageSaveTimer = window.setTimeout(() => {
    saveCurrentImage({silent: true});
  }, 1200);
}

function markImageDirty() {
  state.imageDirty = true;
  scheduleImageAutosave();
  renderAll();
}

function imageMimeType() {
  const name = (state.item && state.item.image ? state.item.image : '').toLowerCase();
  if (name.endsWith('.png')) return 'image/png';
  if (name.endsWith('.webp')) return 'image/webp';
  return 'image/jpeg';
}

async function saveCurrentImage(options = {}) {
  if (!state.item || !state.imageDirty) return true;
  window.clearTimeout(state.imageSaveTimer);
  const imageData = imageLayer.toDataURL(imageMimeType(), 0.95);
  try {
    const data = await api('/api/save-image', {
      method: 'POST',
      body: JSON.stringify({stem: state.item.stem, image: imageData})
    });
    state.imageDirty = false;
    state.item.imageMtime = data.imageMtime;
    if (state.records[state.index]) {
      state.records[state.index].imageMtime = data.imageMtime;
    }
    setStatus(`${options.silent ? '自動儲存圖片' : '已儲存圖片'} ${state.item.image}`);
    renderAll();
    return true;
  } catch (error) {
    setStatus(`圖片儲存失敗: ${error.message}`);
    return false;
  }
}

async function saveCurrentAll() {
  const labelOk = await saveCurrentLabel();
  if (!labelOk) return false;
  return saveCurrentImage();
}

function cleanNumber(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? Math.max(0, Math.min(1, n)) : fallback;
}

function clamp(value, low = 0, high = 1) {
  const n = Number(value);
  if (!Number.isFinite(n)) return low;
  return Math.max(low, Math.min(high, n));
}

function recordLabel() {
  if (!state.records.length) return '0 / 0';
  return `${state.index + 1} / ${state.records.length}`;
}

async function loadInitial() {
  state.config = await api('/api/config');
  ensureDefaults();
  const records = await api('/api/records');
  state.records = records.records;
  if (!state.records.length) {
    setStatus('Dataset/images 或 Dataset/labels 找不到資料');
    renderAll();
    return;
  }
  await loadItem(0);
}

async function loadItem(index) {
  if (!state.records.length) return;
  if (state.imageDirty) {
    const defaults = ensureDefaults();
    if (defaults.autosave) {
      const savedImage = await saveCurrentImage({silent: true});
      if (!savedImage && !confirm('目前圖片尚未儲存，仍要切換並放棄圖片修改嗎？')) return;
    } else if (!confirm('目前圖片尚未儲存，仍要切換並放棄圖片修改嗎？')) {
      return;
    }
  }
  if (state.dirty) {
    const defaults = ensureDefaults();
    if (defaults.autosave) {
      const saved = await saveCurrentLabel({silent: true});
      if (!saved && !confirm('目前標籤尚未儲存，仍要切換嗎？')) return;
    } else if (!confirm('目前標籤尚未儲存，仍要切換嗎？')) {
      return;
    }
  }
  window.clearTimeout(state.saveTimer);
  window.clearTimeout(state.imageSaveTimer);
  const loadToken = state.loadToken + 1;
  state.loadToken = loadToken;
  state.index = Math.max(0, Math.min(state.records.length - 1, index));
  const data = await api(`/api/item?index=${state.index}`);
  state.item = data.record;
  state.objects = data.objects;
  state.errors = data.errors || [];
  state.selected = state.objects.length ? 0 : -1;
  state.hovered = null;
  state.drawMode = {active: false, start: null, current: null};
  state.lineMode = {active: false, points: [], current: null};
  state.imageDrawing = null;
  state.mousePoint = null;
  state.imageDirty = false;
  state.dirty = false;
  state.version = 0;
  clearHistory();
  $('jumpInput').value = state.index + 1;
  setStatus(`已載入 ${recordLabel()}`);
  if (data.imageUrl) {
    image.onload = () => {
      if (loadToken !== state.loadToken) return;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      imageLayer.width = image.naturalWidth;
      imageLayer.height = image.naturalHeight;
      imageLayerCtx.clearRect(0, 0, imageLayer.width, imageLayer.height);
      imageLayerCtx.drawImage(image, 0, 0, imageLayer.width, imageLayer.height);
      resetZoomToFit();
      renderAll();
      preloadNeighbors();
    };
    image.onerror = () => {
      if (loadToken !== state.loadToken) return;
      canvas.width = 960;
      canvas.height = 540;
      imageLayer.width = 960;
      imageLayer.height = 540;
      imageLayerCtx.fillStyle = '#17202a';
      imageLayerCtx.fillRect(0, 0, imageLayer.width, imageLayer.height);
      resetZoomToFit();
      renderAll();
    };
    image.src = data.imageUrl;
  } else {
    image.removeAttribute('src');
    canvas.width = 960;
    canvas.height = 540;
    imageLayer.width = 960;
    imageLayer.height = 540;
    imageLayerCtx.fillStyle = '#17202a';
    imageLayerCtx.fillRect(0, 0, imageLayer.width, imageLayer.height);
    resetZoomToFit();
    renderAll();
  }
}

function preloadNeighbors() {
  for (const offset of [-1, 1]) {
    const record = state.records[state.index + offset];
    if (!record || !record.hasImage) continue;
    const img = new Image();
    img.decoding = 'async';
    img.src = `/image/${record.stem}?mtime=${record.imageMtime || Date.now()}`;
  }
}

function applyViewport() {
  canvas.style.width = `${canvas.width * state.zoom}px`;
  canvas.style.height = `${canvas.height * state.zoom}px`;
  canvas.style.left = `${state.panX}px`;
  canvas.style.top = `${state.panY}px`;
}

function applyZoom(anchorEvent = null, previousZoom = state.zoom) {
  const wrap = canvas.parentElement;
  let anchorX = wrap.clientWidth / 2;
  let anchorY = wrap.clientHeight / 2;
  if (anchorEvent) {
    const wrapRect = wrap.getBoundingClientRect();
    anchorX = anchorEvent.clientX - wrapRect.left;
    anchorY = anchorEvent.clientY - wrapRect.top;
  }
  const imageX = (anchorX - state.panX) / previousZoom;
  const imageY = (anchorY - state.panY) / previousZoom;
  state.panX = anchorX - imageX * state.zoom;
  state.panY = anchorY - imageY * state.zoom;
  applyViewport();
}

function resetZoomToFit() {
  const wrap = canvas.parentElement;
  if (!wrap || !canvas.width || !canvas.height) return;
  const fitX = Math.max(0.1, (wrap.clientWidth - 24) / canvas.width);
  const fitY = Math.max(0.1, (wrap.clientHeight - 24) / canvas.height);
  state.zoom = Math.min(1, fitX, fitY);
  state.panX = Math.round((wrap.clientWidth - canvas.width * state.zoom) / 2);
  state.panY = Math.round((wrap.clientHeight - canvas.height * state.zoom) / 2);
  applyViewport();
}

function drawLabel(text, x, y, color) {
  ctx.font = '16px system-ui, sans-serif';
  const metrics = ctx.measureText(text);
  const width = metrics.width + 12;
  const height = 24;
  const px = Math.max(0, Math.min(canvas.width - width, x));
  const py = Math.max(height, y);
  ctx.fillStyle = color;
  ctx.fillRect(px, py - height, width, height);
  ctx.fillStyle = '#fff';
  ctx.fillText(text, px + 6, py - 7);
}

function boxPixels(obj) {
  const b = obj.box;
  const x1 = (b.cx - b.w / 2) * canvas.width;
  const y1 = (b.cy - b.h / 2) * canvas.height;
  const x2 = (b.cx + b.w / 2) * canvas.width;
  const y2 = (b.cy + b.h / 2) * canvas.height;
  return {x1, y1, x2, y2, cx: b.cx * canvas.width, cy: b.cy * canvas.height};
}

function darkenColor(hex, amount = 0.32) {
  const raw = String(hex || '#00a7ff').replace('#', '');
  const value = raw.length === 6 ? raw : '00a7ff';
  const parts = [0, 2, 4].map((idx) => parseInt(value.slice(idx, idx + 2), 16));
  const darker = parts.map((part) => Math.max(0, Math.round(part * (1 - amount))));
  return `#${darker.map((part) => part.toString(16).padStart(2, '0')).join('')}`;
}

function shouldDrawKeypointCurve(obj) {
  if (!obj || !Array.isArray(obj.keypoints) || obj.keypoints.length < 2) return false;
  const info = classInfo(obj.cls);
  return obj.shape === 'line' || (Number(obj.cls) === 0 && /車道線|lane|line/i.test(info.name));
}

function drawCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (imageLayer.width && imageLayer.height) {
    ctx.drawImage(imageLayer, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = '#17202a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '22px system-ui, sans-serif';
    ctx.fillText('No image', 30, 48);
  }

  state.objects.forEach((obj, idx) => {
    const info = classInfo(obj.cls);
    const p = boxPixels(obj);
    const selected = idx === state.selected;
    const hovered = state.hovered && state.hovered.object === idx;
    const active = selected || hovered;
    const color = hovered ? darkenColor(info.color) : info.color;
    ctx.save();
    ctx.lineWidth = active ? 4 : 2;
    ctx.strokeStyle = color;
    ctx.strokeRect(p.x1, p.y1, p.x2 - p.x1, p.y2 - p.y1);
    ctx.globalAlpha = active ? 0.18 : 0.08;
    ctx.fillStyle = color;
    ctx.fillRect(p.x1, p.y1, p.x2 - p.x1, p.y2 - p.y1);
    ctx.globalAlpha = 1;
    drawLabel(`${idx + 1}. ${info.name} (${obj.cls})`, p.x1, p.y1 - 4, color);

    if (shouldDrawKeypointCurve(obj)) {
      const curvePoints = obj.keypoints.map((kp) => ({x: kp.x * canvas.width, y: kp.y * canvas.height}));
      drawCurveSamples(curvePoints, color, {width: active ? 4 : 3, alpha: active ? 0.95 : 0.78, steps: 12});
    }

    obj.keypoints.forEach((kp, kpIdx) => {
      const x = kp.x * canvas.width;
      const y = kp.y * canvas.height;
      ctx.beginPath();
      ctx.arc(x, y, active ? 5 : 4, 0, Math.PI * 2);
      ctx.fillStyle = kp.v > 0 ? color : '#ffffff';
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
      if (active) {
        ctx.fillStyle = '#111820';
        ctx.font = '11px system-ui, sans-serif';
        ctx.fillText(String(kpIdx), x + 7, y - 7);
      }
    });

    if (selected) {
      const handles = handlePoints(p);
      ctx.fillStyle = '#fff';
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      handles.forEach((h) => {
        ctx.fillRect(h.x - 5, h.y - 5, 10, 10);
        ctx.strokeRect(h.x - 5, h.y - 5, 10, 10);
      });
    }
    ctx.restore();
  });

  if (state.drawMode.active && state.drawMode.start && state.drawMode.current) {
    const a = state.drawMode.start;
    const b = state.drawMode.current;
    const x1 = Math.min(a.x, b.x);
    const y1 = Math.min(a.y, b.y);
    const x2 = Math.max(a.x, b.x);
    const y2 = Math.max(a.y, b.y);
    const info = classInfo(ensureDefaults().newClass);
    ctx.save();
    ctx.setLineDash([10, 6]);
    ctx.lineWidth = 3;
    ctx.strokeStyle = darkenColor(info.color);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.restore();
  }

  drawLineModePreview();

  if (state.imageDrawing) {
    drawImageToolPreview(state.imageDrawing.current || state.imageDrawing.start);
  }
}

function handlePoints(p) {
  return [
    {name: 'nw', x: p.x1, y: p.y1}, {name: 'ne', x: p.x2, y: p.y1},
    {name: 'sw', x: p.x1, y: p.y2}, {name: 'se', x: p.x2, y: p.y2}
  ];
}

function renderObjects() {
  const list = $('objectList');
  list.innerHTML = '';
  if (!state.objects.length) {
    list.innerHTML = '<div class="muted">此標籤沒有物件。</div>';
    return;
  }
  state.objects.forEach((obj, idx) => {
    const info = classInfo(obj.cls);
    const row = document.createElement('div');
    row.className = `object-item ${idx === state.selected ? 'active' : ''}`;
    row.onclick = () => {
      state.selected = idx;
      renderAll();
    };
    row.innerHTML = `
      <span class="swatch" style="background:${info.color}"></span>
      <strong>#${idx + 1}</strong>
      <span>${info.name}</span>
      <span class="muted">cls=${obj.cls}, kp=${obj.keypoints.length}</span>
    `;
    list.appendChild(row);
  });
}

function renderEditor() {
  const panel = $('editorPanel');
  const obj = state.objects[state.selected];
  if (!obj) {
    panel.className = 'muted';
    panel.textContent = '尚未選取物件。';
    return;
  }
  panel.className = '';
  const classes = Object.keys(state.config.classes).sort((a, b) => Number(a) - Number(b));
  panel.innerHTML = `
    <div class="row">
      <label>cls</label>
      <select id="clsSelect"></select>
      <input id="clsInput" type="number" step="1" value="${obj.cls}">
    </div>
    <div class="grid2">
      ${['cx', 'cy', 'w', 'h'].map((key) => `
        <label class="field"><span>${key}</span><input data-box="${key}" type="number" min="0" max="1" step="0.0001" value="${obj.box[key]}"></label>
      `).join('')}
    </div>
    <div class="row">
      <button id="addKpBtn">新增 keypoint</button>
      <button id="removeKpBtn">移除最後 keypoint</button>
    </div>
    <div class="kps" id="kpPanel"></div>
  `;
  const select = $('clsSelect');
  classes.forEach((cls) => {
    const opt = document.createElement('option');
    opt.value = cls;
    opt.textContent = `${cls}: ${classInfo(cls).name}`;
    if (Number(cls) === Number(obj.cls)) opt.selected = true;
    select.appendChild(opt);
  });
  select.onchange = () => {
    remember();
    obj.cls = Number(select.value);
    $('clsInput').value = obj.cls;
    markDirty();
  };
  $('clsInput').onchange = (event) => {
    remember();
    obj.cls = Number(event.target.value || 0);
    markDirty();
  };
  panel.querySelectorAll('[data-box]').forEach((input) => {
    input.onchange = () => {
      remember();
      obj.box[input.dataset.box] = cleanNumber(input.value, obj.box[input.dataset.box]);
      markDirty();
    };
  });
  $('addKpBtn').onclick = () => {
    remember();
    obj.keypoints.push({x: obj.box.cx, y: obj.box.cy, v: ensureDefaults().keypointVisibility});
    markDirty();
  };
  $('removeKpBtn').onclick = () => {
    remember();
    obj.keypoints.pop();
    markDirty();
  };
  renderKeypoints(obj);
}

function renderKeypoints(obj) {
  const panel = $('kpPanel');
  panel.innerHTML = '';
  obj.keypoints.forEach((kp, idx) => {
    const row = document.createElement('div');
    row.className = 'kp-row';
    row.innerHTML = `
      <span class="muted">#${idx}</span>
      <input data-kp="${idx}" data-field="x" type="number" min="0" max="1" step="0.0001" value="${kp.x}">
      <input data-kp="${idx}" data-field="y" type="number" min="0" max="1" step="0.0001" value="${kp.y}">
      <input data-kp="${idx}" data-field="v" type="number" min="0" max="2" step="1" value="${kp.v}">
    `;
    panel.appendChild(row);
  });
  panel.querySelectorAll('input').forEach((input) => {
    input.onchange = () => {
      remember();
      const kp = obj.keypoints[Number(input.dataset.kp)];
      if (input.dataset.field === 'v') kp.v = Number(input.value || 0);
      else kp[input.dataset.field] = cleanNumber(input.value, kp[input.dataset.field]);
      markDirty();
    };
  });
}

function renderDefaults() {
  const panel = $('defaultPanel');
  const defaults = ensureDefaults();
  const classes = Object.keys(state.config.classes).sort((a, b) => Number(a) - Number(b));
  panel.innerHTML = `
    <div class="row">
      <label><input id="autosaveToggle" type="checkbox" ${defaults.autosave ? 'checked' : ''}> 自動儲存</label>
    </div>
    <div class="row">
      <label>cls</label>
      <select id="defaultClsSelect"></select>
      <input id="defaultClsInput" type="number" step="1" value="${defaults.newClass}">
    </div>
    <div class="row">
      <label>v</label>
      <input id="defaultKpV" type="number" min="0" max="2" step="1" value="${defaults.keypointVisibility}">
    </div>
    <div class="row">
      <label>線段 kp</label>
      <input id="defaultLineKpCount" type="number" min="2" max="200" step="1" value="${defaults.lineKeypointCount}">
    </div>
    <div class="kps" id="defaultKpPanel"></div>
    <div class="row">
      <button id="addDefaultKpBtn">新增相對 keypoint</button>
      <button id="removeDefaultKpBtn">移除最後一個</button>
    </div>
  `;

  const select = $('defaultClsSelect');
  classes.forEach((cls) => {
    const opt = document.createElement('option');
    opt.value = cls;
    opt.textContent = `${cls}: ${classInfo(cls).name}`;
    if (Number(cls) === Number(defaults.newClass)) opt.selected = true;
    select.appendChild(opt);
  });
  select.onchange = () => {
    defaults.newClass = Number(select.value);
    $('defaultClsInput').value = defaults.newClass;
    renderAll();
  };
  $('defaultClsInput').onchange = (event) => {
    defaults.newClass = Number(event.target.value || 0);
    renderAll();
  };
  $('autosaveToggle').onchange = (event) => {
    defaults.autosave = event.target.checked;
    if (defaults.autosave && state.dirty) scheduleAutosave();
    renderAll();
  };
  $('defaultKpV').onchange = (event) => {
    defaults.keypointVisibility = Math.max(0, Math.min(2, Number(event.target.value || 0)));
    renderAll();
  };
  $('defaultLineKpCount').onchange = (event) => {
    defaults.lineKeypointCount = Math.max(2, Math.min(200, Math.round(Number(event.target.value || 15))));
    renderAll();
  };
  $('addDefaultKpBtn').onclick = () => {
    defaults.keypoints.push({rx: 0.5, ry: 0.5});
    renderAll();
  };
  $('removeDefaultKpBtn').onclick = () => {
    defaults.keypoints.pop();
    renderAll();
  };
  renderDefaultKeypoints(defaults);
}

function renderDefaultKeypoints(defaults) {
  const panel = $('defaultKpPanel');
  panel.innerHTML = '';
  defaults.keypoints.forEach((kp, idx) => {
    const row = document.createElement('div');
    row.className = 'kp-row';
    row.innerHTML = `
      <span class="muted">#${idx}</span>
      <input data-default-kp="${idx}" data-field="rx" type="number" min="0" max="1" step="0.0001" value="${kp.rx}">
      <input data-default-kp="${idx}" data-field="ry" type="number" min="0" max="1" step="0.0001" value="${kp.ry}">
      <span class="muted">rx/ry</span>
    `;
    panel.appendChild(row);
  });
  panel.querySelectorAll('input').forEach((input) => {
    input.onchange = () => {
      const idx = Number(input.dataset.defaultKp);
      const field = input.dataset.field;
      defaults.keypoints[idx][field] = cleanNumber(input.value, defaults.keypoints[idx][field]);
      renderAll();
    };
  });
}

function renderClasses() {
  const panel = $('classPanel');
  const classes = Object.keys(state.config.classes).sort((a, b) => Number(a) - Number(b));
  panel.innerHTML = '';
  classes.forEach((cls) => {
    const info = classInfo(cls);
    const row = document.createElement('div');
    row.className = 'class-row';
    row.innerHTML = `
      <input data-class="${cls}" data-field="id" type="number" step="1" value="${cls}">
      <input data-class="${cls}" data-field="name" value="${info.name}">
      <input data-class="${cls}" data-field="color" type="color" value="${info.color}">
      <button class="icon" data-remove="${cls}" title="移除類別設定">×</button>
    `;
    panel.appendChild(row);
  });
  panel.querySelectorAll('input').forEach((input) => {
    input.onchange = () => updateClassField(input);
  });
  panel.querySelectorAll('button[data-remove]').forEach((button) => {
    button.onclick = () => {
      delete state.config.classes[button.dataset.remove];
      renderAll();
    };
  });
}

function updateClassField(input) {
  const oldId = input.dataset.class;
  const field = input.dataset.field;
  if (field === 'id') {
    const newId = String(Number(input.value || oldId));
    if (newId !== oldId) {
      state.config.classes[newId] = state.config.classes[oldId];
      delete state.config.classes[oldId];
    }
  } else {
    state.config.classes[oldId][field] = input.value;
  }
  renderAll();
}

function renderErrors() {
  const section = $('errorSection');
  const panel = $('errorPanel');
  if (!state.errors.length) {
    section.style.display = 'none';
    panel.innerHTML = '';
    return;
  }
  section.style.display = '';
  panel.innerHTML = state.errors.map((e) => `<div class="warn">line ${e.line}: ${e.error}<br>${e.raw || ''}</div>`).join('');
}

function renderAll() {
  drawCanvas();
  renderObjects();
  renderEditor();
  renderDefaults();
  renderClasses();
  renderErrors();
  const record = state.item;
  $('stemText').textContent = record ? record.stem : '-';
  $('countText').textContent = record ? recordLabel() : '';
  $('metaText').textContent = record ? `${record.hasImage ? 'image' : 'no image'} / ${record.hasLabel ? 'label' : 'no label'}` : '';
  const dirtyParts = [];
  if (state.saving) dirtyParts.push('儲存中');
  else if (state.dirty) dirtyParts.push(ensureDefaults().autosave ? 'label 等待自動儲存' : 'label 尚未儲存');
  if (state.imageDirty) dirtyParts.push('圖片尚未儲存');
  $('dirtyText').textContent = dirtyParts.join(' / ');
  if ($('imageTool')) $('imageTool').value = state.imageTool;
  $('prevBtn').disabled = state.index <= 0;
  $('nextBtn').disabled = state.index >= state.records.length - 1;
  $('undoBtn').disabled = !state.undoStack.length;
  $('redoBtn').disabled = !state.redoStack.length;
  $('saveBtn').disabled = !state.item || state.saving;
  $('deleteBtn').disabled = !state.item;
  $('lineObjBtn').disabled = !state.item;
  $('lineObjBtn').classList.toggle('toggle-active', Boolean(state.lineMode.active));
  $('lineObjBtn').textContent = state.lineMode.active ? '線段標記中' : '線段標記';
  $('copyObjBtn').disabled = !state.objects[state.selected];
  $('pasteObjBtn').disabled = !state.clipboardObject;
}

function canvasPoint(event) {
  const rect = viewport.getBoundingClientRect();
  const zoom = Math.max(state.zoom, 0.0001);
  return {
    x: (event.clientX - rect.left - state.panX) / zoom,
    y: (event.clientY - rect.top - state.panY) / zoom
  };
}

function isPointerInViewport(event) {
  const rect = viewport.getBoundingClientRect();
  return event.clientX >= rect.left && event.clientX <= rect.right && event.clientY >= rect.top && event.clientY <= rect.bottom;
}

function viewportCenterPoint() {
  return {
    x: ((viewport.clientWidth / 2) - state.panX) / Math.max(state.zoom, 0.0001),
    y: ((viewport.clientHeight / 2) - state.panY) / Math.max(state.zoom, 0.0001),
  };
}

function clampPointToImage(point) {
  return {
    x: Math.max(0, Math.min(canvas.width || 1, point.x)),
    y: Math.max(0, Math.min(canvas.height || 1, point.y)),
  };
}

function hitTest(point) {
  const threshold = Math.max(4, 10 / Math.max(state.zoom, 0.1));
  for (let oi = state.objects.length - 1; oi >= 0; oi--) {
    const obj = state.objects[oi];
    for (let ki = obj.keypoints.length - 1; ki >= 0; ki--) {
      const kp = obj.keypoints[ki];
      const dx = kp.x * canvas.width - point.x;
      const dy = kp.y * canvas.height - point.y;
      if (Math.hypot(dx, dy) <= threshold) return {type: 'keypoint', object: oi, keypoint: ki};
    }
  }
  const selected = state.objects[state.selected];
  if (selected) {
    const p = boxPixels(selected);
    for (const h of handlePoints(p)) {
      if (Math.abs(h.x - point.x) <= threshold && Math.abs(h.y - point.y) <= threshold) {
        return {type: 'resize', object: state.selected, handle: h.name};
      }
    }
  }
  for (let oi = state.objects.length - 1; oi >= 0; oi--) {
    const p = boxPixels(state.objects[oi]);
    if (point.x >= p.x1 && point.x <= p.x2 && point.y >= p.y1 && point.y <= p.y2) {
      return {type: 'move', object: oi};
    }
  }
  return null;
}

function sameHit(a, b) {
  if (!a && !b) return true;
  if (!a || !b) return false;
  return a.type === b.type && a.object === b.object && a.keypoint === b.keypoint && a.handle === b.handle;
}

function cursorForHit(hit) {
  if (!hit) return state.drawMode.active || state.lineMode.active ? 'crosshair' : 'default';
  if (hit.type === 'keypoint') return 'grab';
  if (hit.type === 'move') return 'move';
  if (hit.type === 'resize') return `${hit.handle}-resize`;
  return 'default';
}

function updateHover(point) {
  if (state.dragging || state.panning || state.drawMode.active || state.lineMode.active || state.imageDrawing) return;
  const hit = hitTest(point);
  if (!sameHit(hit, state.hovered)) {
    state.hovered = hit;
    if (hit) state.selected = hit.object;
    setCursor(cursorForHit(hit));
    renderAll();
  }
}

function defaultObjectFromBox(a, b) {
  const aa = clampPointToImage(a);
  const bb = clampPointToImage(b);
  const x1 = clamp(Math.min(aa.x, bb.x) / canvas.width);
  const y1 = clamp(Math.min(aa.y, bb.y) / canvas.height);
  const x2 = clamp(Math.max(aa.x, bb.x) / canvas.width);
  const y2 = clamp(Math.max(aa.y, bb.y) / canvas.height);
  const w = x2 - x1;
  const h = y2 - y1;
  if (w < 0.001 || h < 0.001) return null;
  const defaults = ensureDefaults();
  return {
    cls: Number(defaults.newClass),
    box: {cx: x1 + w / 2, cy: y1 + h / 2, w, h},
    keypoints: defaults.keypoints.map((kp) => ({
      x: clamp(x1 + w * cleanNumber(kp.rx, 0.5)),
      y: clamp(y1 + h * cleanNumber(kp.ry, 0.5)),
      v: Number(defaults.keypointVisibility)
    }))
  };
}

function handleDrawClick(point) {
  if (!state.drawMode.start) {
    state.drawMode.start = point;
    state.drawMode.current = point;
    setStatus('選擇右下點');
    renderAll();
    return;
  }
  const obj = defaultObjectFromBox(state.drawMode.start, point);
  state.drawMode = {active: false, start: null, current: null};
  setCursor('default');
  if (!obj) {
    setStatus('框太小，未建立物件');
    renderAll();
    return;
  }
  remember();
  state.objects.push(obj);
  state.selected = state.objects.length - 1;
  state.hovered = {type: 'move', object: state.selected};
  setStatus('已新增物件');
  markDirty();
}

function lineKeypointCount() {
  const defaults = ensureDefaults();
  return Math.max(2, Math.min(200, Math.round(Number(defaults.lineKeypointCount) || 15)));
}

function catmullRomPoint(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return {
    x: 0.5 * ((2 * p1.x) + (-p0.x + p2.x) * t + (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 + (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3),
    y: 0.5 * ((2 * p1.y) + (-p0.y + p2.y) * t + (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 + (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3),
  };
}

function curveSamples(points, stepsPerSegment = 32) {
  const clean = points
    .filter((p) => p && Number.isFinite(p.x) && Number.isFinite(p.y))
    .map((p) => clampPointToImage(p));
  if (clean.length <= 1) return clean;
  const samples = [];
  const steps = Math.max(2, Math.round(stepsPerSegment));
  for (let i = 0; i < clean.length - 1; i += 1) {
    const p0 = clean[Math.max(0, i - 1)];
    const p1 = clean[i];
    const p2 = clean[i + 1];
    const p3 = clean[Math.min(clean.length - 1, i + 2)];
    for (let step = 0; step <= steps; step += 1) {
      if (i > 0 && step === 0) continue;
      const t = step / steps;
      const point = clean.length === 2
        ? {x: p1.x + (p2.x - p1.x) * t, y: p1.y + (p2.y - p1.y) * t}
        : catmullRomPoint(p0, p1, p2, p3, t);
      samples.push(clampPointToImage(point));
    }
  }
  return samples;
}

function drawCurveSamples(points, color, options = {}) {
  const samples = curveSamples(points, options.steps || 32);
  if (samples.length < 2) return;
  ctx.save();
  if (options.dash) ctx.setLineDash(options.dash);
  ctx.globalAlpha = options.alpha || 1;
  ctx.strokeStyle = color;
  ctx.lineWidth = options.width || 3;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(samples[0].x, samples[0].y);
  samples.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
  ctx.stroke();
  ctx.restore();
}

function pointAtY(samples, targetY, pathRatio) {
  const wantedIndex = pathRatio * Math.max(1, samples.length - 1);
  let best = null;
  let bestScore = Infinity;
  for (let i = 0; i < samples.length - 1; i += 1) {
    const a = samples[i];
    const b = samples[i + 1];
    const low = Math.min(a.y, b.y) - 1e-6;
    const high = Math.max(a.y, b.y) + 1e-6;
    if (targetY < low || targetY > high) continue;
    const denom = b.y - a.y;
    const t = Math.abs(denom) < 1e-6 ? clamp(wantedIndex - i) : clamp((targetY - a.y) / denom);
    const pathIndex = i + t;
    const score = Math.abs(pathIndex - wantedIndex);
    if (score < bestScore) {
      bestScore = score;
      best = {
        x: a.x + (b.x - a.x) * t,
        y: targetY,
      };
    }
  }
  if (best) return clampPointToImage(best);

  let closest = samples[0];
  let closestDelta = Math.abs(samples[0].y - targetY);
  samples.slice(1).forEach((sample) => {
    const delta = Math.abs(sample.y - targetY);
    if (delta < closestDelta) {
      closest = sample;
      closestDelta = delta;
    }
  });
  return clampPointToImage({...closest});
}

function sampleCurveByY(samples, count, first, last) {
  const minY = Math.min(first.y, last.y);
  const maxY = Math.max(first.y, last.y);
  const pathYAsc = first.y <= last.y;
  const result = [];
  for (let i = 0; i < count; i += 1) {
    const ratio = count === 1 ? 0 : i / (count - 1);
    const targetY = minY + (maxY - minY) * ratio;
    result.push(pointAtY(samples, targetY, pathYAsc ? ratio : 1 - ratio));
  }
  return result.sort((a, b) => (a.y - b.y) || (a.x - b.x));
}

function sampleCurveByDistance(samples, count) {
  if (!samples.length) return [];
  const distances = [0];
  for (let i = 1; i < samples.length; i += 1) {
    distances.push(distances[i - 1] + Math.hypot(samples[i].x - samples[i - 1].x, samples[i].y - samples[i - 1].y));
  }
  const total = distances[distances.length - 1];
  if (total < 1e-6) return Array.from({length: count}, () => ({...samples[0]}));
  const result = [];
  let seg = 1;
  for (let i = 0; i < count; i += 1) {
    const target = total * (count === 1 ? 0 : i / (count - 1));
    while (seg < distances.length - 1 && distances[seg] < target) seg += 1;
    const prevDist = distances[seg - 1];
    const nextDist = distances[seg];
    const t = nextDist > prevDist ? (target - prevDist) / (nextDist - prevDist) : 0;
    const a = samples[seg - 1];
    const b = samples[seg];
    result.push({
      x: a.x + (b.x - a.x) * t,
      y: a.y + (b.y - a.y) * t,
    });
  }
  return result.sort((a, b) => (a.y - b.y) || (a.x - b.x));
}

function keypointPixelsFromLine(points, count = lineKeypointCount()) {
  const samples = curveSamples(points, 48);
  if (!samples.length) return [];
  const first = points[0];
  const last = points[points.length - 1];
  if (Math.abs(first.y - last.y) >= 1) {
    return sampleCurveByY(samples, count, first, last);
  }
  return sampleCurveByDistance(samples, count);
}

function boxFromPixelPoints(points) {
  if (!points.length || !canvas.width || !canvas.height) return null;
  const xs = points.map((p) => clampPointToImage(p).x);
  const ys = points.map((p) => clampPointToImage(p).y);
  let x1 = clamp(Math.min(...xs) / canvas.width);
  let x2 = clamp(Math.max(...xs) / canvas.width);
  let y1 = clamp(Math.min(...ys) / canvas.height);
  let y2 = clamp(Math.max(...ys) / canvas.height);
  if (x2 - x1 < 0.001) {
    const cx = (x1 + x2) / 2;
    x1 = Math.max(0, Math.min(0.999, cx - 0.0005));
    x2 = x1 + 0.001;
  }
  if (y2 - y1 < 0.001) {
    const cy = (y1 + y2) / 2;
    y1 = Math.max(0, Math.min(0.999, cy - 0.0005));
    y2 = y1 + 0.001;
  }
  return {cx: x1 + (x2 - x1) / 2, cy: y1 + (y2 - y1) / 2, w: x2 - x1, h: y2 - y1};
}

function lineObjectFromPoints(points) {
  const count = lineKeypointCount();
  const keypointsPx = keypointPixelsFromLine(points, count);
  if (keypointsPx.length < 2 || !canvas.width || !canvas.height) return null;
  const samples = curveSamples(points, 48);
  const box = boxFromPixelPoints(samples.concat(keypointsPx));
  if (!box) return null;
  const defaults = ensureDefaults();
  return {
    shape: 'line',
    cls: Number(defaults.newClass),
    box,
    keypoints: keypointsPx.map((point) => ({
      x: clamp(point.x / canvas.width),
      y: clamp(point.y / canvas.height),
      v: Number(defaults.keypointVisibility),
    })),
  };
}

function drawLineModePreview() {
  const draft = state.lineMode;
  if (!draft.active) return;
  const points = draft.points;
  const info = classInfo(ensureDefaults().newClass);
  const color = info.color;
  const hasGhost = points.length && draft.current && Math.hypot(draft.current.x - points[points.length - 1].x, draft.current.y - points[points.length - 1].y) > 0.5;
  if (hasGhost) {
    drawCurveSamples(points.concat([draft.current]), color, {dash: [8, 6], alpha: 0.45, width: 2});
  }
  if (points.length >= 2) {
    drawCurveSamples(points, color, {width: 4});
    keypointPixelsFromLine(points).forEach((point, idx) => {
      ctx.save();
      ctx.beginPath();
      ctx.arc(point.x, point.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#111820';
      ctx.font = '11px system-ui, sans-serif';
      ctx.fillText(String(idx), point.x + 6, point.y - 6);
      ctx.restore();
    });
  }
  points.forEach((point, idx) => {
    ctx.save();
    ctx.beginPath();
    ctx.arc(point.x, point.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.font = '12px system-ui, sans-serif';
    ctx.fillText(String(idx + 1), point.x + 8, point.y + 4);
    ctx.restore();
  });
}

function beginLineMode() {
  if (!state.item) return;
  state.drawMode = {active: false, start: null, current: null};
  state.lineMode = {active: true, points: [], current: null};
  state.imageDrawing = null;
  state.dragging = null;
  state.panning = null;
  state.hovered = null;
  setCursor('crosshair');
  setStatus(`線段標記：左鍵加點，空格建立 (${lineKeypointCount()} kp)`);
  renderAll();
}

function cancelLineMode(message = '已取消線段標記') {
  state.lineMode = {active: false, points: [], current: null};
  setCursor('default');
  setStatus(message);
  renderAll();
}

function addLinePoint(point) {
  if (!state.lineMode.active) return;
  const next = clampPointToImage(point);
  state.lineMode.points.push(next);
  state.lineMode.current = next;
  setStatus(`線段標記：${state.lineMode.points.length} 點，空格建立`);
  renderAll();
}

function removeLastLinePoint() {
  if (!state.lineMode.active) return;
  state.lineMode.points.pop();
  state.lineMode.current = state.lineMode.points[state.lineMode.points.length - 1] || null;
  setStatus(`線段標記：${state.lineMode.points.length} 點，空格建立`);
  renderAll();
}

function finishLineMode() {
  if (!state.lineMode.active) return;
  const points = state.lineMode.points.slice();
  if (points.length < 2) {
    setStatus('線段至少需要 2 點');
    renderAll();
    return;
  }
  const obj = lineObjectFromPoints(points);
  if (!obj) {
    setStatus('無法建立線段物件');
    renderAll();
    return;
  }
  remember();
  state.lineMode = {active: false, points: [], current: null};
  state.objects.push(obj);
  state.selected = state.objects.length - 1;
  state.hovered = {type: 'move', object: state.selected};
  setCursor(cursorForHit(state.hovered));
  setStatus(`已新增線段物件 (${obj.keypoints.length} kp)`);
  markDirty();
}

function drawSettings() {
  return {
    color: $('drawColor') ? $('drawColor').value : '#ff0000',
    width: Math.max(1, Number($('drawWidth') ? $('drawWidth').value : 8) || 8),
    fill: $('drawFill') ? $('drawFill').value === 'fill' : false,
  };
}

function setupStroke(targetCtx, settings = drawSettings()) {
  targetCtx.strokeStyle = settings.color;
  targetCtx.fillStyle = settings.color;
  targetCtx.lineWidth = settings.width;
  targetCtx.lineCap = 'round';
  targetCtx.lineJoin = 'round';
}

function drawShape(targetCtx, start, end, tool, settings = drawSettings()) {
  setupStroke(targetCtx, settings);
  const x1 = Math.min(start.x, end.x);
  const y1 = Math.min(start.y, end.y);
  const x2 = Math.max(start.x, end.x);
  const y2 = Math.max(start.y, end.y);
  targetCtx.beginPath();
  if (tool === 'rect') {
    targetCtx.rect(x1, y1, x2 - x1, y2 - y1);
  } else if (tool === 'circle') {
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const rx = Math.max(1, (x2 - x1) / 2);
    const ry = Math.max(1, (y2 - y1) / 2);
    targetCtx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  }
  if (settings.fill) targetCtx.fill();
  else targetCtx.stroke();
}

function drawImageToolPreview(previewPoint) {
  if (!state.imageDrawing || state.imageTool === 'brush') return;
  ctx.save();
  ctx.setLineDash([8, 5]);
  drawShape(ctx, state.imageDrawing.start, previewPoint, state.imageTool, state.imageDrawing.settings);
  ctx.restore();
}

function beginImageDraw(point) {
  rememberImage();
  setCursor('crosshair');
  state.imageDrawing = {
    start: point,
    current: point,
    last: point,
    moved: false,
    settings: drawSettings(),
  };
  if (state.imageTool === 'brush') {
    setupStroke(imageLayerCtx, state.imageDrawing.settings);
    imageLayerCtx.beginPath();
    imageLayerCtx.moveTo(point.x, point.y);
  }
}

function continueImageDraw(point) {
  if (!state.imageDrawing) return;
  state.imageDrawing.current = point;
  if (state.imageTool === 'brush') {
    setupStroke(imageLayerCtx, state.imageDrawing.settings);
    imageLayerCtx.lineTo(point.x, point.y);
    imageLayerCtx.stroke();
    state.imageDrawing.last = point;
    state.imageDrawing.moved = true;
    state.imageDirty = true;
  }
  renderAll();
}

function endImageDraw(point) {
  if (!state.imageDrawing) return;
  if (state.imageTool === 'rect' || state.imageTool === 'circle') {
    drawShape(imageLayerCtx, state.imageDrawing.start, point, state.imageTool, state.imageDrawing.settings);
  } else if (state.imageTool === 'brush' && !state.imageDrawing.moved) {
    setupStroke(imageLayerCtx, state.imageDrawing.settings);
    imageLayerCtx.beginPath();
    imageLayerCtx.arc(point.x, point.y, state.imageDrawing.settings.width / 2, 0, Math.PI * 2);
    imageLayerCtx.fill();
  }
  state.imageDrawing = null;
  setStatus('圖片已修改，按儲存覆蓋原圖');
  markImageDirty();
}

function deleteObjectAt(index) {
  if (index < 0 || index >= state.objects.length) return;
  remember();
  state.objects.splice(index, 1);
  state.selected = Math.min(index, state.objects.length - 1);
  state.hovered = null;
  setStatus('已刪除物件');
  markDirty();
}

function toggleKeypointVisibility(hit) {
  if (!hit || hit.type !== 'keypoint') return false;
  const obj = state.objects[hit.object];
  if (!obj) return false;
  const kp = obj.keypoints[hit.keypoint];
  if (!kp) return false;
  remember();
  kp.v = Number(kp.v) === 0 ? 1 : 0;
  state.selected = hit.object;
  state.hovered = {...hit};
  setStatus(`keypoint #${hit.keypoint} v=${kp.v}`);
  markDirty();
  return true;
}

function copySelectedObject() {
  const sourceIndex = state.hovered ? state.hovered.object : state.selected;
  const obj = state.objects[sourceIndex];
  if (!obj) return;
  const x1 = obj.box.cx - obj.box.w / 2;
  const y1 = obj.box.cy - obj.box.h / 2;
  state.clipboardObject = {
    shape: obj.shape,
    cls: obj.cls,
    w: obj.box.w,
    h: obj.box.h,
    keypoints: obj.keypoints.map((kp) => ({
      rx: obj.box.w > 0 ? (kp.x - x1) / obj.box.w : 0.5,
      ry: obj.box.h > 0 ? (kp.y - y1) / obj.box.h : 0.5,
      v: kp.v,
    })),
  };
  state.selected = sourceIndex;
  setStatus(`已複製物件 #${sourceIndex + 1}`);
  renderAll();
}

function pasteCopiedObject() {
  if (!state.clipboardObject) {
    setStatus('尚未複製物件');
    return;
  }
  const clip = state.clipboardObject;
  const mouse = state.mousePoint;
  const center = mouse && mouse.x >= 0 && mouse.x <= canvas.width && mouse.y >= 0 && mouse.y <= canvas.height
    ? mouse
    : viewportCenterPoint();
  const clampedCenter = clampPointToImage(center);
  const w = Math.max(0.001, Math.min(1, Number(clip.w)));
  const h = Math.max(0.001, Math.min(1, Number(clip.h)));
  const cx = Math.max(w / 2, Math.min(1 - w / 2, clampedCenter.x / canvas.width));
  const cy = Math.max(h / 2, Math.min(1 - h / 2, clampedCenter.y / canvas.height));
  const x1 = cx - w / 2;
  const y1 = cy - h / 2;
  const obj = {
    shape: clip.shape,
    cls: clip.cls,
    box: {cx, cy, w, h},
    keypoints: clip.keypoints.map((kp) => ({
      x: clamp(x1 + w * cleanNumber(kp.rx, 0.5)),
      y: clamp(y1 + h * cleanNumber(kp.ry, 0.5)),
      v: Number(kp.v),
    })),
  };
  remember();
  state.objects.push(obj);
  state.selected = state.objects.length - 1;
  state.hovered = {type: 'move', object: state.selected};
  setStatus('已貼上物件');
  markDirty();
}

function beginPan(event) {
  state.panning = {
    x: event.clientX,
    y: event.clientY,
    panX: state.panX,
    panY: state.panY,
  };
  state.hovered = null;
  setCursor('grabbing');
}

viewport.addEventListener('mousedown', (event) => {
  state.mousePoint = canvasPoint(event);
  if (state.lineMode.active) {
    event.preventDefault();
    if (event.button === 1) {
      beginPan(event);
    } else if (event.button === 0) {
      addLinePoint(state.mousePoint);
    }
    return;
  }
  if (event.button === 2) {
    event.preventDefault();
    beginImageDraw(state.mousePoint);
    return;
  }
  if (event.button === 1) {
    event.preventDefault();
    beginPan(event);
    return;
  }
  if (event.button !== 0) return;
  const point = canvasPoint(event);
  if (state.drawMode.active) {
    handleDrawClick(point);
    return;
  }
  const hit = hitTest(point);
  if (!hit) {
    beginPan(event);
    return;
  }
  state.selected = hit.object;
  state.dragging = {...hit, start: point, changed: false};
  setCursor('grabbing');
  renderAll();
});

window.addEventListener('mousemove', (event) => {
  if (state.panning) {
    state.panX = state.panning.panX + (event.clientX - state.panning.x);
    state.panY = state.panning.panY + (event.clientY - state.panning.y);
    applyViewport();
    state.mousePoint = canvasPoint(event);
    return;
  }
  if (state.imageDrawing) {
    const point = canvasPoint(event);
    state.mousePoint = point;
    continueImageDraw(point);
    return;
  }
  if (isPointerInViewport(event)) {
    const point = canvasPoint(event);
    state.mousePoint = point;
    if (state.lineMode.active) {
      state.lineMode.current = clampPointToImage(point);
      renderAll();
      return;
    }
    if (state.drawMode.active && state.drawMode.start) {
      state.drawMode.current = point;
      renderAll();
      return;
    }
    if (!state.dragging) updateHover(point);
  }
  if (!state.dragging) return;
  const point = canvasPoint(event);
  const drag = state.dragging;
  const obj = state.objects[drag.object];
  if (!obj) return;
  const dx = (point.x - drag.start.x) / canvas.width;
  const dy = (point.y - drag.start.y) / canvas.height;
  drag.start = point;
  if (!drag.changed) {
    remember();
    drag.changed = true;
  }

  if (drag.type === 'keypoint') {
    const kp = obj.keypoints[drag.keypoint];
    kp.x = cleanNumber(point.x / canvas.width, kp.x);
    kp.y = cleanNumber(point.y / canvas.height, kp.y);
  } else if (drag.type === 'move') {
    moveObjectWithKeypoints(obj, dx, dy);
  } else if (drag.type === 'resize') {
    resizeBox(obj, drag.handle, point.x / canvas.width, point.y / canvas.height);
  }
  markDirty();
});

window.addEventListener('mouseup', (event) => {
  if (state.imageDrawing) {
    endImageDraw(canvasPoint(event));
  }
  state.panning = null;
  state.dragging = null;
  setCursor(cursorForHit(state.hovered));
});

viewport.addEventListener('mouseleave', () => {
  if (state.dragging || state.panning || state.drawMode.active || state.lineMode.active || state.imageDrawing) return;
  state.hovered = null;
  setCursor('default');
  renderAll();
});

viewport.addEventListener('wheel', (event) => {
  event.preventDefault();
  state.mousePoint = canvasPoint(event);
  const previousZoom = state.zoom;
  const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;
  state.zoom = Math.max(0.08, Math.min(8, state.zoom * factor));
  applyZoom(event, previousZoom);
}, {passive: false});

viewport.addEventListener('auxclick', (event) => {
  if (event.button === 1) event.preventDefault();
});

viewport.addEventListener('contextmenu', (event) => {
  event.preventDefault();
});

function moveObjectWithKeypoints(obj, dx, dy) {
  const prevCx = obj.box.cx;
  const prevCy = obj.box.cy;
  obj.box.cx = Math.max(obj.box.w / 2, Math.min(1 - obj.box.w / 2, obj.box.cx + dx));
  obj.box.cy = Math.max(obj.box.h / 2, Math.min(1 - obj.box.h / 2, obj.box.cy + dy));
  const actualDx = obj.box.cx - prevCx;
  const actualDy = obj.box.cy - prevCy;
  obj.keypoints.forEach((kp) => {
    kp.x = clamp(kp.x + actualDx);
    kp.y = clamp(kp.y + actualDy);
  });
}

function resizeBox(obj, handle, x, y) {
  let x1 = obj.box.cx - obj.box.w / 2;
  let y1 = obj.box.cy - obj.box.h / 2;
  let x2 = obj.box.cx + obj.box.w / 2;
  let y2 = obj.box.cy + obj.box.h / 2;
  const oldX1 = x1;
  const oldY1 = y1;
  const oldW = Math.max(0.001, obj.box.w);
  const oldH = Math.max(0.001, obj.box.h);
  const keypointRatios = obj.keypoints.map((kp) => ({
    kp,
    rx: (kp.x - oldX1) / oldW,
    ry: (kp.y - oldY1) / oldH,
  }));
  if (handle.includes('w')) x1 = cleanNumber(x, x1);
  if (handle.includes('e')) x2 = cleanNumber(x, x2);
  if (handle.includes('n')) y1 = cleanNumber(y, y1);
  if (handle.includes('s')) y2 = cleanNumber(y, y2);
  if (x2 < x1) [x1, x2] = [x2, x1];
  if (y2 < y1) [y1, y2] = [y2, y1];
  obj.box.w = Math.max(0.001, x2 - x1);
  obj.box.h = Math.max(0.001, y2 - y1);
  obj.box.cx = x1 + obj.box.w / 2;
  obj.box.cy = y1 + obj.box.h / 2;
  keypointRatios.forEach(({kp, rx, ry}) => {
    kp.x = clamp(x1 + obj.box.w * rx);
    kp.y = clamp(y1 + obj.box.h * ry);
  });
}

$('prevBtn').onclick = () => loadItem(state.index - 1);
$('nextBtn').onclick = () => loadItem(state.index + 1);
$('jumpBtn').onclick = () => loadItem(Number($('jumpInput').value || 1) - 1);
$('undoBtn').onclick = () => undoStep();
$('redoBtn').onclick = () => redoStep();
$('addObjBtn').onclick = () => {
  const center = clampPointToImage(viewportCenterPoint());
  const halfW = canvas.width * 0.1;
  const halfH = canvas.height * 0.1;
  const obj = defaultObjectFromBox(
    {x: center.x - halfW, y: center.y - halfH},
    {x: center.x + halfW, y: center.y + halfH}
  );
  if (!obj) return;
  remember();
  state.objects.push(obj);
  state.selected = state.objects.length - 1;
  state.hovered = {type: 'move', object: state.selected};
  setStatus('已新增物件');
  markDirty();
};
$('lineObjBtn').onclick = () => {
  if (state.lineMode.active) cancelLineMode();
  else beginLineMode();
};
$('removeObjBtn').onclick = () => {
  deleteObjectAt(state.selected);
};
$('copyObjBtn').onclick = () => {
  copySelectedObject();
};
$('pasteObjBtn').onclick = () => {
  pasteCopiedObject();
};
$('addClassBtn').onclick = () => {
  let id = 0;
  while (state.config.classes[String(id)]) id += 1;
  state.config.classes[String(id)] = {name: `cls ${id}`, color: palette[id % palette.length]};
  renderAll();
};
$('saveConfigBtn').onclick = async () => {
  state.config = await api('/api/config', {method: 'POST', body: JSON.stringify(state.config)});
  setStatus('類別設定已儲存');
  renderAll();
};
$('saveBtn').onclick = async () => {
  await saveCurrentAll();
};
$('imageTool').onchange = (event) => {
  state.imageTool = event.target.value;
  state.imageDrawing = null;
  setCursor(cursorForHit(state.hovered));
  setStatus(`右鍵繪圖: ${event.target.options[event.target.selectedIndex].textContent}`);
  renderAll();
};
$('deleteBtn').onclick = async () => {
  if (!state.item) return;
  const deletedIndex = state.index;
  const data = await api('/api/delete', {method: 'POST', body: JSON.stringify({stem: state.item.stem})});
  state.records = data.records;
  state.dirty = false;
  if (!state.records.length) {
    state.item = null;
    state.objects = [];
    setStatus('已移到 Trash，沒有剩餘資料');
    renderAll();
  } else {
    await loadItem(Math.min(deletedIndex, state.records.length - 1));
    setStatus(`已移到 Trash: ${data.moved.length} 個檔案`);
  }
};

window.addEventListener('keydown', (event) => {
  const key = event.key.toLowerCase();
  const editing = Boolean(event.target && event.target.matches && event.target.matches('input, select, textarea'));
  if (state.pendingKeypointToggle && key !== 'control') {
    state.pendingKeypointToggle = null;
  }
  if (!editing && key === 'control' && !event.repeat && state.hovered && state.hovered.type === 'keypoint') {
    state.pendingKeypointToggle = {...state.hovered};
    event.preventDefault();
    return;
  }
  if ((event.ctrlKey || event.metaKey) && key === 's') {
    event.preventDefault();
    saveCurrentAll();
    return;
  }
  if ((event.ctrlKey || event.metaKey) && key === 'z') {
    event.preventDefault();
    if (event.shiftKey) redoStep();
    else undoStep();
    return;
  }
  if ((event.ctrlKey || event.metaKey) && key === 'y') {
    event.preventDefault();
    redoStep();
    return;
  }
  if (!editing && (event.ctrlKey || event.metaKey) && key === 'c') {
    event.preventDefault();
    copySelectedObject();
    return;
  }
  if (!editing && (event.ctrlKey || event.metaKey) && key === 'v') {
    event.preventDefault();
    pasteCopiedObject();
    return;
  }
  if (editing) return;
  if (state.lineMode.active) {
    if (key === ' ') {
      event.preventDefault();
      finishLineMode();
      return;
    }
    if (key === 'escape') {
      event.preventDefault();
      cancelLineMode();
      return;
    }
    if (key === 'backspace' || key === 'delete') {
      event.preventDefault();
      removeLastLinePoint();
      return;
    }
    event.preventDefault();
    return;
  }
  if (key === 'q' || key === 'delete') {
    const objectIndex = state.hovered ? state.hovered.object : -1;
    if (objectIndex >= 0) {
      event.preventDefault();
      deleteObjectAt(objectIndex);
    }
    return;
  }
  if (key === 'arrowup' || key === 'a') loadItem(state.index - 1);
  if (key === 'arrowdown' || key === 'd') loadItem(state.index + 1);
  if (key === 'l') {
    event.preventDefault();
    beginLineMode();
    return;
  }
  if (key === 's') {
    event.preventDefault();
    if (!state.item) return;
    state.drawMode = {active: true, start: null, current: null};
    state.lineMode = {active: false, points: [], current: null};
    state.hovered = null;
    setCursor('crosshair');
    setStatus('選擇左上點');
    renderAll();
  }
  if (key === 'escape' && state.drawMode.active) {
    state.drawMode = {active: false, start: null, current: null};
    setCursor('default');
    setStatus('已取消新增物件');
    renderAll();
  }
});

window.addEventListener('keyup', (event) => {
  const key = event.key.toLowerCase();
  if (key !== 'control') return;
  const pending = state.pendingKeypointToggle;
  state.pendingKeypointToggle = null;
  if (!pending) return;
  event.preventDefault();
  toggleKeypointVisibility(pending);
});

window.addEventListener('blur', () => {
  state.pendingKeypointToggle = null;
});

loadInitial().catch((error) => {
  console.error(error);
  setStatus(error.message);
});
</script>
</body>
</html>
"""


class LabelEditorHandler(BaseHTTPRequestHandler):
    server_version = "LabelEditor/1.0"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def send_json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text: str, content_type: str = "text/html; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(HTTPStatus.OK.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND.value)
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        with path.open("rb") as fh:
            shutil.copyfileobj(fh, self.wfile)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/":
                self.send_text(HTML)
            elif path == "/api/records":
                records = list_records()
                self.send_json({"records": records, "count": len(records)})
            elif path == "/api/config":
                self.send_json(read_config())
            elif path == "/api/item":
                self.handle_get_item(parsed.query)
            elif path.startswith("/image/"):
                stem = safe_stem(unquote(path.removeprefix("/image/")))
                image_path = image_path_for_stem(stem)
                if not image_path:
                    self.send_error(HTTPStatus.NOT_FOUND.value)
                else:
                    self.send_file(image_path)
            else:
                self.send_error(HTTPStatus.NOT_FOUND.value)
        except Exception as exc:  # noqa: BLE001
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def handle_get_item(self, query: str) -> None:
        params = parse_qs(query)
        records = list_records()
        if not records:
            self.send_json({"error": "No records found"}, HTTPStatus.NOT_FOUND)
            return
        if "stem" in params:
            stem = safe_stem(params["stem"][0])
            index = next((idx for idx, item in enumerate(records) if item["stem"] == stem), -1)
            if index < 0:
                self.send_json({"error": "Record not found"}, HTTPStatus.NOT_FOUND)
                return
        else:
            index = int(params.get("index", ["0"])[0])
            index = max(0, min(len(records) - 1, index))
        record = records[index]
        objects, errors = read_label(record["stem"])
        img = image_path_for_stem(record["stem"])
        image_url = None
        if img:
            image_url = f"/image/{record['stem']}?mtime={int(img.stat().st_mtime)}"
        self.send_json(
            {
                "index": index,
                "record": record,
                "objects": objects,
                "errors": errors,
                "imageUrl": image_url,
            }
        )

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            data = read_json_body(self)
            if parsed.path == "/api/save":
                stem = safe_stem(str(data.get("stem", "")))
                objects = data.get("objects")
                if not isinstance(objects, list):
                    raise ValueError("objects must be a list")
                write_label(stem, objects)
                self.send_json({"ok": True})
            elif parsed.path == "/api/save-image":
                stem = safe_stem(str(data.get("stem", "")))
                path = write_image_from_data_url(stem, str(data.get("image", "")))
                self.send_json({"ok": True, "imageMtime": int(path.stat().st_mtime)})
            elif parsed.path == "/api/delete":
                stem = safe_stem(str(data.get("stem", "")))
                moved = move_to_trash(stem)
                self.send_json({"ok": True, "moved": moved, "records": list_records()})
            elif parsed.path == "/api/config":
                self.send_json(write_config(data))
            else:
                self.send_error(HTTPStatus.NOT_FOUND.value)
        except Exception as exc:  # noqa: BLE001
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def run(host: str, port: int) -> None:
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer((host, candidate), LabelEditorHandler)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"No available port from {port} to {port + 19}")
    url = f"http://{host}:{server.server_port}/"
    print(f"Label editor running at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual editor for Dataset/images and Dataset/labels.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not DATASET_DIR.exists():
        raise SystemExit("Dataset directory not found")
    run(args.host, args.port)


if __name__ == "__main__":
    main()
