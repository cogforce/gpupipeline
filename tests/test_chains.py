import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from gpu_pipeline.mflux_image_server import _generate

from gpu_pipeline import (InferenceClient, InferencePipeline, ModelSpec, PipelineConfig,
                          PipelineService, RuntimeModel)
from gpu_pipeline.inputs import constraints, resolve_inputs
from gpu_pipeline.metrics import SystemMetrics
from gpu_pipeline.runtimes import _infer_sdcpp_image
from scripts.gpu_pipeline_widget_bridge import handle as bridge


class TestMetrics(SystemMetrics):
    async def check_pressure(self):
        return self.paused

    async def monitor(self, changed):
        await asyncio.Future()


class FakeModels:
    memory_budget_bytes = 100
    max_resident_models = 1

    def __init__(self, root):
        self.root = root
        self.models = {
            "cold": RuntimeModel("cold", "mlx", "", 50),
            "text": RuntimeModel("text", "mlx", "", 50),
            "draw": RuntimeModel("draw", "stable-diffusion.cpp", "", 50,
                                 task="image-generation", max_reference_images=2),
            "scale": RuntimeModel("scale", "mlx-image", "", 50, task="image-upscale"),
            "vision": RuntimeModel("vision", "mlx-vlm", "", 50, task="vision"),
        }
        from gpu_pipeline.loras import Catalog
        self.loras = Catalog([], root / "loras.json")
        self.calls = []
        self.loads = []
        self.held = asyncio.Event()
        self.release = asyncio.Event()

    def model_spec(self, name):
        return ModelSpec(name, self.models[name].memory_bytes)

    async def load_model(self, name):
        self.loads.append(name)

    async def unload_model(self, name):
        pass

    async def infer(self, name, context):
        self.calls.append((name, context))
        if name == "text":
            if context.get("text") == "hold":
                self.held.set()
                await self.release.wait()
            return context["text"]
        if name == "draw":
            path = self.root / "image.png"
            if context["prompt"] != "missing":
                path.write_bytes(b"mock")
            return {"path": str(path), "type": "image"}
        return context


def example():
    return [
        {"name": "make", "model": "draw", "context": {"prompt": "moon"}},
        {"name": "scale", "model": "scale", "inputs": {"image": "make.output.path"}},
    ]


class ChainTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = FakeModels(self.root)
        self.metrics = TestMetrics()
        self.path = self.root / "pipeline.sock"
        self.client = InferenceClient(self.path)
        await self.start_service()

    async def start_service(self):
        self.pipeline = InferencePipeline(self.models, PipelineConfig(pressure_timeout_seconds=0.1),
                                          metrics=self.metrics)
        self.service = PipelineService(self.pipeline, self.path)
        self.task = asyncio.create_task(self.service.serve_forever())
        for _ in range(100):
            if self.path.is_socket():
                return
            await asyncio.sleep(0.01)
        self.fail("service failed to start")

    async def asyncTearDown(self):
        self.models.release.set()
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def test_update_admission(self):
        async def reserve():
            data, _, writer = await self.client._call({"op": "prepare_update"})
            writer.close()
            return data["ready"]
        self.assertTrue(await reserve())
        self.assertFalse(await reserve())
        with self.assertRaisesRegex(RuntimeError, "update in progress"):
            await self.client.submit_chain(example())
        self.service._handoff_until = 0
        handle = await self.client.submit_chain(example())
        self.assertFalse(await reserve())
        self.models.release.set()
        await handle.result()

    async def test_adapter_catalog_and_reference_recipe(self):
        catalog = await self.client.loras()
        self.assertEqual(catalog["adapters"], [])
        self.assertEqual(catalog["tested_stacks"], [])
        self.models.models["draw"] = RuntimeModel("draw", "stable-diffusion.cpp",
                                                 "klein-9b.gguf", 1, task="image-generation")
        steps = [
            {"name": "paint", "model": "draw", "context": {"prompt": "sky", "loras": []}},
            {"name": "edit", "model": "draw", "context": {"prompt": "blue", "loras": []},
             "inputs": {"image_paths": ["paint.output.path"]}},
        ]
        result = await (await self.client.submit_chain(steps)).result()
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(self.models.calls[-1][1]["image_paths"], [str((self.root / "image.png").resolve())])
        steps[1]["context"].pop("loras")
        steps[1]["inputs"]["loras"] = "paint.output"
        with self.assertRaisesRegex(RuntimeError, "catalog ID"):
            await self.client.submit_chain(steps)

    async def test_chain_reconnect_and_restart(self):
        job = await self.client.submit_chain(example())
        await job.close()
        response = await self.client.get(job.request_id, wait=True)
        result = response["result"]
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["output"]["image"], str(self.root / "image.png"))
        self.assertEqual(len(result["steps"]), 2)
        self.assertGreaterEqual(result["steps"][0]["result"]["total_seconds"], 0)
        self.assertEqual(await self.client.cancel(job.request_id), result)
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        await self.start_service()
        with self.assertRaisesRegex(RuntimeError, "unknown request_id"):
            await self.client.get(job.request_id)
        self.assertTrue((self.root / "image.png").exists())

    async def test_nested_input_preflight(self):
        self.models.models["mm"] = RuntimeModel("mm", "mlx", "", 50,
                                                 task="multimodal-chat", max_reference_images=1)
        part = {"type": "image", "path": "/missing.png"}
        for model, context in [
            ("mm", {"messages": [{"role": "user", "content": [part]}]}),
            ("mm", {"video_frames": ["/missing.png"]}),
            ("vision", {"video_frames": ["/missing.png"]}),
        ]:
            with self.assertRaisesRegex(RuntimeError, "existing"):
                await self.client.submit(model, context)
        with self.assertRaisesRegex(RuntimeError, "at most"):
            await self.client.submit("mm", {"messages": [{"content": [part, part]}]})
        self.assertEqual(self.models.loads, [])

    async def test_metadata_cannot_feed_upscaler(self):
        self.models.models["frames"] = RuntimeModel("frames", "mlx-image", "", 50,
                                                     task="frame-interpolation")
        with self.assertRaisesRegex(RuntimeError, "does not produce a file"):
            await self.client.submit_chain([example()[0],
                {"name": "mid", "model": "frames", "inputs": {
                    "frame1": "make.output.path", "frame2": "make.output.path"}},
                {"name": "scale", "model": "scale", "inputs": {"image": "mid.output.path"}}])
        self.assertEqual(self.models.loads, [])

    async def test_validate_before_loading(self):
        for mapping in ["scale.output", "bad.output", "make.output.width", "make"]:
            steps = example()
            steps[1]["inputs"]["image"] = mapping
            with self.assertRaises(RuntimeError):
                await self.client.submit_chain(steps)
        with self.assertRaisesRegex(RuntimeError, "unique"):
            await self.client.submit_chain([example()[0]] * 2)
        with self.assertRaisesRegex(RuntimeError, "at most"):
            await self.client.submit_chain([example()[0], {
                "name": "edit", "model": "draw", "context": {"prompt": "go"},
                "inputs": {"images": ["make.output.path"] * 3}}])
        with self.assertRaisesRegex(RuntimeError, "prompt"):
            await self.client.submit("draw", {"images": ["bad"]})
        self.assertEqual(self.models.loads, [])

    async def test_missing_artifact_skips_dependent_step(self):
        steps = example()
        steps[0]["context"]["prompt"] = "missing"
        steps.append({"name": "last", "model": "text", "context": {"text": "done"}})
        result = await (await self.client.submit_chain(steps)).result()
        self.assertEqual(result["error_code"], "invalid_step_input")
        self.assertEqual([s["status"] for s in result["steps"]], ["succeeded", "failed", "skipped"])
        self.assertEqual(self.models.loads, ["draw"])

    async def test_cancel_from_another_client(self):
        job = await self.client.submit_chain([
            {"name": "first", "model": "text", "context": {"text": "hold"}}, *example()])
        await asyncio.wait_for(self.models.held.wait(), 2)
        peer = InferenceClient(self.path)
        self.assertEqual((await peer.get(job.request_id))["steps"][0]["status"], "running")
        queued = await peer.submit("text", {"text": "another job"})
        self.assertEqual((await self.client.cancel(queued.request_id))["status"], "cancelled")
        self.assertEqual((await queued.result())["status"], "cancelled")
        cancelled = await peer.cancel(job.request_id)
        self.assertEqual(cancelled, await job.result())
        self.assertEqual(cancelled, await peer.cancel(job.request_id))
        self.assertEqual([s["status"] for s in cancelled["steps"]], ["cancelled", "skipped", "skipped"])
        self.assertEqual(len(self.models.calls), 1)

    async def test_prompt_and_multiple_references(self):
        path = self.root / "input.png"
        path.write_bytes(b"fixture")
        catalog = {m["name"]: m for m in await self.client.models()}
        self.assertEqual(catalog["draw"]["input_constraints"]["max_images"], 2)
        result = await (await self.client.submit_chain([
            {"name": "write", "model": "text", "context": {"text": "add stars"}},
            example()[0],
            {"name": "edit", "model": "draw", "context": {"image": str(path)},
             "inputs": {"prompt": "write.output", "reference_images": ["make.output"]}},
            {"name": "describe", "model": "vision", "context": {"prompt": "describe"},
             "inputs": {"images": ["make.output.path", "edit.output.path"]}},
        ])).result()
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(self.models.calls[2][1], {"prompt": "add stars", "image_paths": [
            str(path.resolve()), str((self.root / "image.png").resolve())]})
        self.assertEqual(len(result["output"]["images"]), 2)
        self.assertEqual(result["output"]["prompt"], "describe")
        await self.client.infer("draw", {"prompt": "edit", "reference_images": [str(path)]})
        self.assertEqual(self.models.calls[-1][1]["image_paths"], [str(path.resolve())])

    def test_mflux_edit_and_prompt_only(self):
        model = Mock()
        paths = ["a.png", "b.png"]
        with self.assertRaisesRegex(ValueError, "Flux2KleinEdit"):
            _generate(model, False, paths, prompt="night")
        model.generate_image.assert_not_called()
        _generate(model, False, [], prompt="day")
        model.generate_image.assert_called_once_with(prompt="day")
        _generate(model, True, paths, prompt="night")
        model.generate_image.assert_called_with(prompt="night", image_paths=paths)

    def test_multipart_edit(self):
        paths = [self.root / "a.png", self.root / "b.png"]
        for path in paths:
            path.write_bytes(b"fixture-" + path.name.encode())
        context = resolve_inputs(self.models.models["draw"], {
            "prompt": "combine both", "reference_images": [str(p) for p in paths]})
        with patch("urllib.request.urlopen") as send, patch.object(Path, "home", return_value=self.root):
            send.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"data": [{"b64_json": "YWJj"}]})
            out = _infer_sdcpp_image("http://localhost/v1", context)
        request = send.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/images/edits"))
        self.assertIn(b"combine both", request.data)
        self.assertLess(request.data.index(b"fixture-a.png"), request.data.index(b"fixture-b.png"))
        self.assertEqual(out.text["reference_count"], 2)

    def test_multimodal_chat_prompt_and_reference(self):
        model = RuntimeModel("chat", "llama.cpp", "", 50, task="multimodal-chat")
        path = self.root / "photo.png"
        path.write_bytes(b"fixture")
        self.assertTrue(constraints(model)["accepts_prompt"])
        self.assertEqual(resolve_inputs(model, {"prompt": "describe", "reference_images": str(path)}),
                         {"prompt": "describe", "images": [str(path)]})

    def test_model_limits(self):
        model = RuntimeModel("style", "sd-cli", "", 50, task="image-generation")
        self.assertFalse(constraints(model)["accepts_reference_images"])
        with self.assertRaisesRegex(ValueError, "at most 0"):
            resolve_inputs(model, {"prompt": "p", "image": "/not-used"})
        klein = RuntimeModel("style", "sd-cli", "flux-2-klein-9b.gguf", 50, task="image-generation")
        self.assertTrue(constraints(klein)["accepts_reference_images"])
        model = RuntimeModel("edit", "mflux", "", 50, task="image-generation")
        self.assertTrue(constraints(model)["accepts_reference_images"])
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            resolve_inputs(model, {"prompt": "p", "width": 513})
        model = RuntimeModel("vision", "mlx-vlm", "/sam3", 50, task="vision")
        self.assertEqual(constraints(model)["max_images"], 1)

    async def test_pressure_error_survives_socket(self):
        self.metrics.paused = True
        job = await self.client.submit_chain(example())
        result = await asyncio.wait_for(job.result(), 2)
        self.assertTrue(result["retryable"])
        self.assertEqual(result["error_code"], "memory_pressure_timeout")
        self.assertEqual(result["steps"][1]["status"], "skipped")
        self.assertFalse(self.models.loads)

    async def test_widget_cannot_write(self):
        server = await asyncio.start_unix_server(bridge, path=str(self.root / "bridge.sock"))
        async with server:
            client = InferenceClient(self.root / "bridge.sock")
            with self.assertRaisesRegex(RuntimeError, "only supports status"):
                await client.cancel("test")

    @unittest.skipUnless(os.environ.get("GPU_PIPELINE_SWIFT_TEST"), "opt-in Swift client")
    async def test_swift_client(self):
        for mode in ("normal", "paused"):
            self.metrics.paused = mode == "paused"
            if self.metrics.paused:
                self.models.loads.clear()
            process = await asyncio.create_subprocess_exec(
                os.environ["GPU_PIPELINE_SWIFT_TEST"], str(self.path), mode)
            self.assertEqual(await asyncio.wait_for(process.wait(), 15), 0)
            if self.metrics.paused:
                self.assertFalse(self.models.loads)
