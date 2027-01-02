import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gpu_pipeline import guidance, image_jobs
from gpu_pipeline.loras import Catalog
from gpu_pipeline.runtimes import RuntimeModel


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model = self.root / "klein-9b.gguf"
        self.model.write_bytes(b"checkpoint")
        self.cfg = RuntimeModel("base", "stable-diffusion.cpp", str(self.model), 1,
                                task="image-generation", sdcpp_vae_path=str(self.model),
                                sdcpp_llm_path=str(self.model))
        self.rows = {}
        for name in ["Ink", "Metal"]:
            path = self.root / name
            path.write_text(name)
            key = hashlib.sha256(name.encode()).hexdigest()
            self.rows[key] = dict(id=key, name=name, family="klein-9b", strength=1,
                                  path=str(path), trigger=name, hint="", category="Test")
        self.keys = list(self.rows)
        self.path = self.root / "loras.json"
        self.path.write_text(json.dumps(self.rows))
        self.catalog = Catalog([self.cfg], self.path)

    def install(self, **kwargs):
        source = self.root / "evidence.json"
        source.write_text(json.dumps(dict(models=[dict(sha256=self.keys[0], **kwargs)])))
        return guidance.import_index(self.root, source)

    def test_override_and_version(self):
        self.install(base_model="Flux.2 Klein 9B", triggers=["Paint <subject>"], status="required")
        card = self.catalog.query()["adapters"][0]
        self.assertEqual(card["trigger"], "Ink")
        self.assertEqual(card["guidance"]["phrases"], ["Paint <subject>"])
        self.assertEqual(card["compatible_models"], ["base"])
        (self.root / "Ink").write_text("changed")
        card = self.catalog.query()["adapters"][0]
        self.assertTrue(card["missing"])
        self.assertFalse(card["guidance"]["phrases"])
        with self.assertRaises(ValueError):
            self.install(triggers=["wrong"])

    def test_sources_and_malformed(self):
        self.assertEqual(guidance.normalize({})["status"], "unknown")
        self.assertEqual(guidance.normalize({"triggers": ["ink"]})["status"], "suggested")
        self.install(status="unnecessary")
        for bad in ["<lora:bad:1>", "a\nb", 5, "A"*513]:
            with self.assertRaises(ValueError):
                self.install(phrases=[bad])
        self.assertEqual(self.catalog.query()["adapters"][0]["guidance"]["status"], "unnecessary")

    def test_conflict(self):
        for base, family in [("Flux.2 Klein 4B-base", "klein-4b"), ("Pony", "sdxl"),
                             ("Illustrious", "sdxl")]:
            self.install(base_model=base)
            cards = [dict(id=self.keys[0], family=family, missing=False, compatible_models=["alias"])]
            guidance.enrich(cards, self.root)
            self.assertTrue(cards[0]["guidance"]["conflict"])
            self.assertFalse(cards[0]["compatible_models"])

    def test_execution_and_privacy(self):
        layers = [dict(id=k, strength=s, use_trigger=True) for k, s in zip(self.keys, [0.4, 0.7])]
        def runner(cmd, cwd):
            prompt = cmd[cmd.index("-p")+1].split(" <lora:")[0]
            self.assertEqual(prompt, "Ink Metal private subject")
            Path(cmd[cmd.index("-o")+1]).write_bytes(b"fixture")
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

        def run():
            image_jobs.run(self.cfg, dict(prompt="private subject", loras=layers),
                           catalog=self.catalog, runner=runner)
        with patch.object(image_jobs, "HOME", self.root), patch.object(image_jobs, "executable", return_value="cli"), \
                patch("gpu_pipeline.capabilities._png", return_value=True):
            with self.assertRaises(RuntimeError):
                run()
            self.assertFalse(self.catalog.query()["tested_stacks"])
            with patch.object(image_jobs, "verify_application"):
                run()
        guidance._checkpoint.cache_clear()
        with patch.object(guidance, "_checkpoint", side_effect=AssertionError("catalog hashed checkpoint")):
            stack, = self.catalog.query()["tested_stacks"]
        self.assertEqual(stack["checkpoint"], "base")
        self.assertEqual([v["id"] for v in stack["layers"]], self.keys)
        self.assertNotIn("private subject", (self.root / guidance.RUNS).read_text())
        self.model.write_bytes(b"different checkpoint")
        self.assertFalse(self.catalog.query()["tested_stacks"])

    def test_identical_checkpoint_copies_keep_separate_history(self):
        other = self.root / "copy-klein-9b.gguf"
        other.write_bytes(self.model.read_bytes())
        layers = [dict(id=k, strength=0.5) for k in self.keys]
        guidance.record(self.root, guidance.checkpoint(self.model), layers)
        guidance.record(self.root, guidance.checkpoint(other), layers[::-1])
        models = [dict(name=name) for name in ("first", "second")]
        configs = dict(first=self.cfg, second=SimpleNamespace(path=other))
        cards = [dict(id=k, compatible_models=list(configs)) for k in self.keys]
        runs = guidance.tested(self.root, models, configs, cards)
        self.assertEqual(runs, [dict(checkpoint="first", layers=layers),
                                dict(checkpoint="second", layers=layers[::-1])])
