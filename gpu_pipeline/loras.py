"""Local adapter catalog. No client-supplied executable, weights path or prompt tag."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from pathlib import Path

from . import guidance, samples
from .discovery import _private_file, adapter_files, inspect_adapter

from .sd_checkpoints import FAMILIES as SD_FAMILIES, PROFILES, adapter_family

KLEIN = ("klein-4b", "klein-9b", "klein-base-9b")


FAMILIES = KLEIN + SD_FAMILIES


def family(name):
    text = re.sub("[^a-z0-9]", "", name.lower())
    matches = [key for key in KLEIN if key.replace("-", "") in text]
    return matches[0] if len(matches) == 1 else ""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matches_file(path, key):
    try:
        return not path.is_symlink() and path.is_file() and digest(path) == key
    except OSError:
        return False


def number(value, low, high, label):
    if type(value) not in (float, int) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{label} must be between {low} and {high}")
    return value


def supported(cfg):
    if getattr(cfg, "sd_architecture", None):
        return cfg.sd_family
    return (cfg.task == "image-generation" and cfg.runtime in ("sd-cli", "stable-diffusion.cpp")
            and family(Path(cfg.path).name))


# Reviewed filename suggestions are hints, never saved without confirmation.
_CATEGORIES = json.loads(Path(__file__).with_name("categories.json").read_text())
_SAMPLE = "f7e4fdead5391dea3df8bb03a75b8607c13902bf0b3655bd738a63cf7d7803cb"
_PNG_HASH = "987cc9a4287bb1c2bdd213d287fce0fb7c38095e1ed6f5ed751a64bc2fed7c46"


def card(row, models, sample=None):
    key = row["id"]
    missing = sample is None and not matches_file(Path(row["path"]), key)
    aliases = [m["name"] for m in models if not missing and row["family"]
               and m["family"] == row["family"]]
    preview = None
    if not missing and key == _SAMPLE and row["family"] == "klein-9b":
        path = Path(__file__).with_name("previews") / (key + ".png")
        if matches_file(path, _PNG_HASH):
            preview = dict(path=str(path), mime_type="image/png", width=512, height=512,
                           strength=0.7, reference_count=2, seed=42)
    suggestion = None
    if row["category"].strip().casefold() in ("", "uncategorized"):
        suggestion = _CATEGORIES.get(key)
        if not suggestion:
            name = row["name"].casefold()
            suggestion = next((label for token, label in (
                ("pixelart", "Pixel art"), ("pixel-art", "Pixel art"),
                ("pencil", "Pencil & sketch"), ("watercolor", "Illustration & painting"),
                ("slider", "Utility sliders")) if token in name), None)
    size = dict(min=256, max=1024, multiple=16, default=512)
    inputs = dict(prompt=dict(type="string", required=True),
                  image_paths=dict(type="array", ordered=True, items="local_path"),
                  width=size, height=size, steps=dict(min=1, max=100, default=4),
                  seed=dict(min=0, max=2147483647, default=42),
                  guidance=dict(min=0, max=30, default=1),
                  loras=dict(ordered=True, id=key, enabled=True, use_trigger=False,
                             strength=dict(min=-2 if row["negative"] else 0,
                                           max=2, default=row["strength"])))
    if row["family"] in SD_FAMILIES:
        inputs.update(negative_prompt=dict(type="string"), strength=dict(min=0, max=1, default=0.65),
                      sampler=["euler", "euler_a", "heun", "dpm2", "dpm++2m"],
                      mask_path=dict(type="local_png", requires="initial_image"))
        inputs["image_paths"]["max"] = 1
        inputs["steps"]["default"] = 24
        inputs["guidance"]["default"] = 7
    return dict(row, sample=sample, missing=missing, suggested_category=suggestion, preview=preview,
                compatible_models=aliases, inputs=inputs,
                result=dict(kind="file", mime_type="image/png", field="path",
                            fields=["width", "height", "model", "checkpoint",
                                    "reference_count", "applied", "recipe"]))


class Catalog:
    def __init__(self, models, path):
        self.path = path
        self.lock = threading.RLock()
        self.models = {m.name: m for m in models if supported(m)}
        self.rows = None
        self.defaults = {}

    def _read(self):
        if self.rows is not None:
            return
        self._original = self.path.read_bytes() if self.path.exists() else None
        rows = json.loads(self._original) if self._original is not None else {}
        for model in self.models.values():
            if not model.lora_path:
                continue
            path = Path(model.lora_path).expanduser()
            try:
                entry = inspect_adapter(path)
                if not entry:
                    continue
                key = digest(path)
            except (OSError, ValueError, RecursionError):
                continue
            self.defaults[model.name] = key
            rows.setdefault(key, dict(entry, id=key, family=supported(model), strength=model.lora_scale))
        for row in rows.values():
            row.setdefault("negative", False)
        self.rows = rows

    def snapshot(self):
        with self.lock:
            self._read()
            return dict(self.rows)

    def model_samples(self):
        # Read the last committed registry without competing with an active
        # discovery scan or hashing every adapter in the model picker.
        folder = self.path.parent / "lora-samples"
        index = samples.read_index(folder)
        if not index:
            return {}
        try:
            rows = json.loads(self.path.read_bytes())
        except (ValueError, OSError, RecursionError):
            return {}
        if not isinstance(rows, dict):
            return {}
        families = {}
        evidence = guidance.read(self.path.parent / guidance.INDEX)
        for key, row in rows.items():
            if not isinstance(row, dict) or row.get("id") != key or row.get("family") not in FAMILIES:
                continue
            sample = samples.lookup(folder, index, row)
            if sample and not guidance.lookup(evidence, key, row["family"])["conflict"]:
                families.setdefault(row["family"], {})[key] = sample
        return {name: families[supported(cfg)] for name, cfg in self.models.items()
                if supported(cfg) in families}

    def query(self, roots=(), changes=None, revision=None):
        with self.lock:
            current = self.snapshot()
            rows = dict(current)
            warnings = []
            for path in adapter_files(roots):
                try:
                    entry = inspect_adapter(path)
                    if not entry:
                        continue
                    key = digest(path)
                    if key in rows:
                        previous = Path(rows[key]["path"])
                        if previous != path and not matches_file(previous, key):
                            rows[key] = dict(rows[key], path=str(path))
                            warnings.append(f"Moved: {path}")
                        continue
                    hint = family(entry["hint"])
                    # A generic 9B label cannot distinguish distilled from base.
                    target = hint if hint in ("klein-4b", "klein-base-9b") else ""
                    target = target or adapter_family(entry["hint"])
                    rows[key] = dict(entry, id=key, family=target, strength=1.0, negative=False)
                except (OSError, ValueError, RecursionError) as exc:
                    warnings.append(f"{path}: {exc}")
            token = hashlib.sha256(json.dumps([current, rows], sort_keys=True).encode()).hexdigest()
            if changes is not None:
                if not revision or revision != token:
                    raise ValueError("Catalog or files changed. Preview again.")
                saved = dict(current)
                for patch in changes:
                    if not isinstance(patch, dict) or patch.get("id") not in rows or patch.keys() - {
                            "id", "category", "family", "name", "strength", "trigger", "negative"}:
                        raise ValueError("Invalid adapter update")
                    key = patch["id"]
                    row = rows[key] | patch
                    if row["family"] not in (*FAMILIES, ""):
                        raise ValueError("Unknown checkpoint family")
                    detected = adapter_family(row.get("hint", ""))
                    if detected and row["family"] and not any(
                            detected in group and row["family"] in group for group in PROFILES.values()):
                        raise ValueError("LoRA architecture conflicts with metadata")
                    for field in ("name", "category", "trigger"):
                        value = row[field]
                        if not isinstance(value, str) or len(value) > 256 or (field != "trigger" and not value.strip()):
                            raise ValueError(f"Invalid {field}")
                    if type(row["negative"]) is not bool:
                        raise ValueError("negative must indicate confirmed negative strength support")
                    number(row["strength"], -2 if row["negative"] else 0, 2, "Default strength")
                    saved[key] = row
                temp = _private_file(self.path, json.dumps(saved, indent=2).encode(), ".new-")
                try:
                    original = self.path.read_bytes() if self.path.exists() else None
                    if self.path.is_symlink() or original != self._original:
                        raise ValueError("Adapter catalog changed externally. Restart the service and rescan.")
                    if original is not None:
                        _private_file(self.path, original, ".bak-")
                    self._original = temp.read_bytes()
                    try:
                        os.replace(temp, self.path)
                    except OSError:
                        self._original = original
                        raise
                finally:
                    temp.unlink(missing_ok=True)
                self.rows = saved
                return self.query()
            models = [dict(name=m.name, family=supported(m), default_id=self.defaults.get(m.name),
                           default_strength=m.lora_scale)
                      for m in self.models.values()]
            folder = self.path.parent / "lora-samples"
            index = samples.read_index(folder)
            cards = [card(r, models, samples.lookup(folder, index, r)) for r in rows.values()]
            guidance.enrich(cards, self.path.parent)
            return dict(revision=token, warnings=warnings, models=models, adapters=cards,
                        tested_stacks=guidance.tested(self.path.parent, models, self.models, cards))

    def resolve(self, cfg, context, *, verify_files=True):
        items = context.get("loras")
        # A catalog scan may hash many gigabytes. No adapter is needed here.
        if getattr(cfg, "sd_architecture", None) and not cfg.lora_path and (
                "loras" not in context or items == []):
            return []
        rows = self.snapshot()
        if "loras" not in context:
            if cfg.name not in self.defaults:
                raise ValueError("Configured LoRA missing or invalid")
            items = [dict(id=self.defaults[cfg.name], strength=cfg.lora_scale)]
        if not isinstance(items, list):
            raise ValueError("loras must be an ordered array")
        selected = []
        seen = set()
        for item in items:
            if not isinstance(item, dict) or item.keys() - {"id", "strength", "enabled", "use_trigger"}:
                raise ValueError("Unsupported LoRA parameter")
            key = item.get("id")
            if not isinstance(key, str) or key not in rows or key in seen:
                raise ValueError("Unknown or repeated adapter ID")
            seen.add(key)
            row = rows[key]
            enabled, trigger = item.get("enabled", True), item.get("use_trigger", False)
            if type(enabled) is not bool or type(trigger) is not bool:
                raise ValueError("Expected boolean enabled and use_trigger")
            scale = number(item.get("strength", row["strength"]), -2 if row["negative"] else 0, 2, "LoRA strength")
            if not enabled or not scale:
                continue
            opt_in = context.get("allow_cross_lineage") is True and getattr(cfg, "sd_architecture", None) == "sdxl"
            if opt_in and row["family"] != supported(cfg):
                evidence = (cfg.verified_sd_pairs or {}).get(key)
                opt_in = bool(evidence) and (not verify_files or digest(Path(cfg.path).expanduser()) == evidence)
            if not supported(cfg) or (row["family"] != supported(cfg) and
                                      not (opt_in and row["family"] in PROFILES["sdxl"])):
                raise ValueError(f"Confirm compatibility of {row['name']} with {cfg.name}")
            source = Path(row["path"])
            if source.is_symlink() or not source.is_file() or (verify_files and digest(source) != key):
                raise ValueError(f"Missing or changed LoRA: {row['name']}. Rescan.")
            selected.append(dict(id=key, path=str(source), strength=scale,
                                 trigger=row["trigger"] if trigger else ""))
        return selected
