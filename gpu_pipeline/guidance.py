"""Offline, digest-bound LoRA guidance. Never persist prompts from jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from functools import lru_cache

from .discovery import _private_file
from .samples import fingerprint

INDEX = "lora-guidance.json"
RUNS = "lora-stacks.json"
LIMIT = 8 * 1024 * 1024
LOCK = threading.Lock()
SHA = re.compile("[a-f0-9]{64}")
BASES = {"Flux.2 Klein 4B": "klein-4b", "Flux.2 Klein 4B-base": "klein-base-4b",
         "Flux.2 Klein 9B": "klein-9b", "Flux.2 Klein 9B-base": "klein-base-9b",
         "SDXL 1.0": "sdxl", "SD 1.5": "sd15", "Pony": "pony", "Illustrious": "illustrious"}


def read(path, *, strict=False):
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a local JSON file")
        with path.open("rb") as stream:
            data = stream.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("Oversized index")
        obj = json.loads(data)
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object")
        return obj
    except (OSError, ValueError, RecursionError):
        if strict:
            raise
        return {}


def save(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    if len(data) > LIMIT:
        raise ValueError("Oversized index")
    temp = _private_file(path, data, ".tmp-")
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def text(value, limit=512):
    if (not isinstance(value, str) or len(value) > limit or not value.isprintable()
            or "<lora:" in value.lower() or "[trigger]" in value.lower()):
        raise ValueError("Invalid guidance text")
    return value.strip()


def normalize(item):
    if not isinstance(item, dict):
        raise ValueError("Invalid guidance record")
    words = item.get("phrases", item.get("triggers", []))
    if not isinstance(words, list) or len(words) > 64:
        raise ValueError("Invalid trigger choices")
    words = list(dict.fromkeys(filter(None, (text(w) for w in words))))
    state = item.get("status", "suggested" if words else "unknown")
    if state not in ("required", "suggested", "unnecessary", "unknown"):
        raise ValueError("Invalid trigger state")
    if (state == "required" and not words) or (state == "unknown" and words):
        raise ValueError("Inconsistent trigger evidence")
    base = text(item.get("base_model", item.get("family", "")), 80)
    return dict(phrases=words, status=state, source=text(item.get("source", ""), 500),
                evidence=text(item.get("evidence", "Version metadata"), 100),
                example=text(item.get("example", ""), 1024),
                family=BASES.get(base, base.lower()), conflict=text(item.get("conflict", ""), 256))


def import_index(folder, source):
    rows = read(folder / "loras.json", strict=True)
    records = read(source, strict=True).get("models")
    if not isinstance(records, list):
        raise ValueError("Expected models array")
    index = {}
    for item in records:
        key = str(item.get("sha256", "")).lower() if isinstance(item, dict) else ""
        if not SHA.fullmatch(key) or key not in rows:
            continue
        if key in index:
            raise ValueError("Duplicate record " + key)
        row = rows[key]
        path = Path(row["path"])
        if row["id"] != key or path.is_symlink() or not path.is_file():
            raise ValueError("Rescan adapter " + key)
        stamp = fingerprint(path)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != key or fingerprint(path) != stamp:
                raise ValueError("Changed adapter " + key)
        index[key] = normalize(item)
    if not index:
        raise ValueError("No matching adapters")
    save(folder / INDEX, index)
    return len(index)


def lookup(index, key, family):
    try:
        info = normalize(index.get(key, {}))
    except ValueError:
        info = normalize({})
        info["conflict"] = "Invalid local evidence. Review before pairing."
    if info["family"] and info["family"] != family:
        info["conflict"] = f"Source reports {info['family']}. Catalog reports {family or 'unknown'}."
    return info


def enrich(cards, folder):
    index = read(folder / INDEX)
    for card in cards:
        info = lookup(index, card["id"], card["family"])
        if card["missing"] or info["conflict"]:
            card["compatible_models"] = []
        if card["missing"]:
            info = normalize({})
            info["conflict"] = "Missing or changed file. Rescan before pairing."
        card["guidance"] = info
    return cards


@lru_cache(maxsize=32)
def _checkpoint(path, stamp):
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    if tuple(fingerprint(path)) != stamp:
        raise ValueError("Checkpoint changed")
    return value


def _identity(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError("Missing checkpoint")
    stamp = tuple(fingerprint(path))
    return path, stamp, hashlib.sha256(json.dumps(stamp).encode()).hexdigest()


def checkpoint(path):
    path, stamp, identity = _identity(path)
    return _checkpoint(path, stamp), identity


def stack_key(layers):
    if not isinstance(layers, list) or not 2 <= len(layers) <= 128:
        raise ValueError("Invalid stack")
    result = []
    for item in layers:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not SHA.fullmatch(item["id"])):
            raise ValueError("Invalid adapter")
        scale = item.get("strength")
        if type(scale) not in (int, float) or not 0 < abs(scale) <= 2:
            raise ValueError("Invalid strength")
        if any(layer["id"] == item["id"] for layer in result):
            raise ValueError("Repeated adapter")
        result.append(dict(id=item["id"], strength=scale))
    return result


def record(folder, verified, adapters):
    digest, identity = verified
    layers = stack_key(adapters)
    with LOCK:
        history = read(folder / RUNS)
        # Bind successful runs to the exact local file without recording paths.
        previous = history.get(identity)
        runs = previous.get("layers") if isinstance(previous, dict) else []
        if not isinstance(runs, list):
            runs = []
        history[identity] = dict(digest=digest, layers=[layers] + [s for s in runs if s != layers][:31])
        save(folder / RUNS, history)


def tested(folder, models, configs, cards):
    history = read(folder / RUNS)
    if not history:
        return []
    allowed = {a["id"]: set(a["compatible_models"]) for a in cards}
    output = []
    # Catalog reads may hold a lock. Only stat files here, never hash model weights.
    known = {key: v.get("layers") for key, v in history.items()
             if SHA.fullmatch(key) and isinstance(v, dict) and isinstance(v.get("digest"), str)
             and SHA.fullmatch(v["digest"])}
    for model in models:
        name = model["name"]
        try:
            runs = known.get(_identity(configs[name].path)[2])
        except (OSError, ValueError, RuntimeError):
            continue
        if not isinstance(runs, list):
            continue
        for stack in runs[:32]:
            try:
                layers = stack_key(stack)
            except ValueError:
                continue
            if all(name in allowed.get(layer["id"], ()) for layer in layers):
                output.append(dict(checkpoint=name, layers=layers))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--folder", type=Path, default=Path.home() / "Library/Application Support/GPU Pipeline")
    args = parser.parse_args()
    print("Imported", import_index(args.folder, args.source), "adapters")
