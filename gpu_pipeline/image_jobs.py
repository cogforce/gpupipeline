"""One-shot Metal jobs. Each invocation owns its model and output directory."""
import os
import math
import re
import tempfile
import subprocess
import uuid
from pathlib import Path

HOME = Path.home() / "Library/Application Support/GPU Pipeline"
MAPS = ("basecolor", "roughness", "ao", "height", "normal")


def executable():
    binary = Path(os.environ.get("SD_SERVER", HOME / "runtimes/stable-diffusion.cpp/sd-server")).with_name("sd-cli")
    if not os.access(binary, os.X_OK):
        raise FileNotFoundError(f"Install a compatible Metal sd-cli next to sd-server at {binary}")
    return str(binary)


def _execute(cmd, *, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, timeout=1800, stdin=subprocess.DEVNULL)


def run(cfg, context, *, runner=_execute, catalog=None):
    if not isinstance(context, dict):
        raise ValueError("Expected an image job object")
    if cfg.task == "video-generation":
        from .wan import render
        return render(cfg, context, runner)
    if cfg.task == "image-generation":
        return styled(cfg, context, runner=runner, catalog=catalog)
    source = context.get("image")
    if isinstance(source, dict):
        source = source.get("path")
    if not isinstance(source, str) or not Path(source).expanduser().is_file():
        raise ValueError("image must be a readable local file")
    source = Path(source).expanduser().resolve()
    model = Path(cfg.path).expanduser().resolve()
    job = HOME / "generated-images" / uuid.uuid4().hex
    out = job / "output"
    cmd = [executable(), "--mmap", "--max-vram", "6"]
    if cfg.task == "material-maps":
        if model.name != "qwen_image_edit_2509_int8_convrot.safetensors":
            raise ValueError("Tatami requires the configured Qwen Image Edit 2509 INT8 checkpoint")
        cmd += ["--lora-apply-mode", "forward", "-M", "dgl", "--script", str(Path(__file__).with_name("tatami.dgl"))]
    elif cfg.task == "controlled-generation":
        kind = context.get("control_type")
        if kind not in ("openpose", "depth", "scribble", "canny", "normal", "segment", "tile"):
            raise ValueError("Supply a supported control_type and a prepared control image")
        prompt = context.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt is required")
        strength = float(context.get("strength", 0.9))
        steps = int(context.get("steps", 20))
        if not 0 <= strength <= 1 or not 1 <= steps <= 50:
            raise ValueError("Expected strength 0–1 and steps 1–50")
        if not cfg.control_path or not Path(cfg.control_path).is_file():
            raise ValueError("Missing SDXL Union control weights")
        cmd += ["-m", str(model), "--control-net", cfg.control_path, "--control-image", str(source),
                "--control-type", kind, "--control-strength", str(strength), "-p", prompt,
                "--steps", str(steps), "-W", "512", "-H", "512", "-o", str(out / "result.png")]
    else:
        raise ValueError("Unknown sd-cli task")
    out.mkdir(parents=True)
    if cfg.task == "material-maps":
        (job / "models").symlink_to(model.parent.parent)
        (job / "input").mkdir()
        (job / "input/texture.png").symlink_to(source)
    try:
        completed = runner(cmd, cwd=job)
    finally:
        (job / "models").unlink(missing_ok=True)
        (job / "input/texture.png").unlink(missing_ok=True)
    if completed.returncode:
        raise RuntimeError((completed.stdout + completed.stderr)[-1000:].decode(errors="replace"))
    def artifact(pattern):
        files = list(out.glob(pattern))
        if len(files) != 1 or not files[0].stat().st_size:
            raise RuntimeError(f"Missing or ambiguous output {pattern}")
        return str(files[0])
    if cfg.task == "material-maps":
        maps = {key: artifact(f"comfy-tatami-{key}*.png") for key in MAPS}
        return {"type": "material-maps", "maps": maps, "height_npy": artifact("*.npy")}
    return {"type": "image", "path": artifact("result.png"), "mime_type": "image/png",
            "width": 512, "height": 512, "control_type": kind}


def verify_application(log, expected):
    """Check both the CLI's parsed multiplier map and full tensor count per file."""
    if not expected:
        return
    section = re.search(r'\bloras: "\{(.*?)\}"', log, re.S)
    scales = dict(re.findall(r'"([^"]+)":\s*"([^"]+)"', section[1])) if section else {}
    if set(scales) != set(expected):
        raise RuntimeError("Could not verify selected LoRAs in runtime settings")
    for path, adapter in expected.items():
        # The CLI records the staging link in its settings, but the loader
        # reports the canonical weight path. Match only those two exact names.
        names = {path, str(Path(path).resolve())}
        counts = [(a, b) for a, b, name in re.findall(
            r"\((\d+) / (\d+)\) LoRA tensors have been applied, lora_file_path = (.+?)(?: --- lora\.hpp:\d+)?$",
            log, re.M) if name in names]
        if " = apply_lora(" in log:
            binding = re.search(r'(\w+) = load_lora\("' + re.escape(path) + r'"\)', log)
            weight = binding and re.search(r'= apply_lora\([^,]+, ' + re.escape(binding[1])
                                            + r', weight = ([^,]+),', log)
            if not weight or not math.isclose(float(weight[1]), adapter["strength"], rel_tol=1e-5):
                raise RuntimeError(f"Execution weight mismatch for LoRA {adapter['id']}")
        if (not counts or any(a != b or not int(a) for a, b in counts)
                or not math.isclose(float(scales[path]), adapter["strength"], rel_tol=1e-5)
                or any("incompatible LoRA tensors" in line for line in log.splitlines())):
            raise RuntimeError(f"LoRA {adapter['id']} was not fully applied at the requested strength")


def styled(cfg, context, *, runner=_execute, catalog=None):
    from .inputs import resolve_inputs
    from .loras import number
    if catalog is None:
        raise ValueError("Missing LoRA catalog")
    context = resolve_inputs(cfg, context)
    extra = context.keys() - {"prompt", "text", "width", "height", "image_paths", "loras",
                              "seed", "steps", "guidance"}
    sd = getattr(cfg, "sd_architecture", None)
    if sd:
        extra -= {"negative_prompt", "sampler", "strength", "allow_cross_lineage", "mask_path"}
    if extra:
        raise ValueError(f"Unsupported edit settings: {sorted(extra)}")
    adapters = catalog.resolve(cfg, context)
    prompt = context.get("prompt", context.get("text"))
    triggers = [a["trigger"] for a in adapters if a["trigger"]]
    rendered = " ".join([*triggers, prompt])
    if "<lora:" in rendered.lower():
        raise ValueError("Use catalog IDs instead of LoRA tags")
    refs = context.get("image_paths", [])
    w, h = (int(context.get(k, 512)) for k in ("width", "height"))
    seed = number(context.get("seed", 42), 0, 2147483647, "seed")
    from .sd_checkpoints import defaults
    preset = defaults(cfg) or dict(steps=4, guidance=1)
    steps = number(context.get("steps", preset["steps"]), 1, 100, "steps")
    guidance = number(context.get("guidance", preset["guidance"]), 0, 30, "guidance")
    if type(seed) is not int or type(steps) is not int:
        raise ValueError("seed and steps must be integers")
    weights = [cfg.path, cfg.sdcpp_vae_path, cfg.sdcpp_llm_path]
    options = {}
    if sd:
        from .sd_checkpoints import identify
        if identify(Path(cfg.path).expanduser(), details=True) != (sd, getattr(cfg, "sd_role", None) or "base"):
            raise ValueError("Checkpoint architecture mismatch")
        sampler = context.get("sampler", preset["sampler"])
        if sampler not in ("euler", "euler_a", "heun", "dpm2", "dpm++2m"):
            raise ValueError("Unsupported sampler")
        negative = context.get("negative_prompt", "")
        if not isinstance(negative, str) or "<lora:" in negative.lower():
            raise ValueError("Invalid negative prompt")
        options.update(negative_prompt=negative, sampler=sampler)
        if refs:
            options["strength"] = number(context.get("strength", 0.65), 0, 1, "strength")
        elif "strength" in context:
            raise ValueError("Image strength requires an initial image")
        if "mask_path" in context:
            if not refs or not isinstance(context["mask_path"], str):
                raise ValueError("Mask requires an initial image")
            mask = Path(context["mask_path"]).expanduser().resolve()
            from .capabilities import _png
            if not _png(str(mask), (w, h)) or not _png(refs[0], (w, h)):
                raise ValueError("Mask and initial image must be PNGs matching output dimensions")
            options["mask_path"] = str(mask)
        weights = [cfg.path] + ([cfg.sdcpp_vae_path] if cfg.sdcpp_vae_path else [])
    if not all(p and Path(p).expanduser().is_file() for p in weights):
        raise ValueError("Configure Klein diffusion, VAE and text encoder files")
    model = str(Path(cfg.path).expanduser().resolve())
    if sd:
        args = ["-m", model, "--sampling-method", sampler, "-n", negative]
        if cfg.sdcpp_vae_path:
            args += ["--vae", str(Path(cfg.sdcpp_vae_path).expanduser().resolve())]
        if refs:
            args += ["-i", refs[0], "--strength", str(options["strength"])]
            if "mask_path" in options:
                args += ["--mask", options["mask_path"]]
    else:
        args = ["--diffusion-model", model, "--vae", str(Path(cfg.sdcpp_vae_path).expanduser().resolve()),
                "--llm", str(Path(cfg.sdcpp_llm_path).expanduser().resolve())]
    from . import guidance as evidence
    before = None
    if len(adapters) > 1 and hasattr(catalog, "path"):
        try:
            before = evidence.checkpoint(model)
        except (OSError, ValueError):
            pass
    job = HOME / "generated-images" / uuid.uuid4().hex
    job.mkdir(parents=True, mode=0o700)
    path = job / "result.png"
    with tempfile.TemporaryDirectory(dir=job) as directory:
        expected = {}
        for i, adapter in enumerate(adapters):
            link = Path(directory) / f"adapter{i:03}.safetensors"
            link.symlink_to(adapter["path"])
            expected[str(link)] = adapter
            rendered += f" <lora:{link.stem}:{adapter['strength']}>"
        cmd = [executable(), *args,
               "--log-level", "debug", "--lora-model-dir", directory, "--lora-apply-mode", "forward",
               "-p", rendered, "--steps", str(steps), "--cfg-scale", str(guidance), "--seed", str(seed),
               "-W", str(w), "-H", str(h), "-o", str(path)]
        for ref in ([] if sd else refs):
            cmd.extend(["-r", ref])
        try:
            result = runner(cmd, cwd=job)
            if result.returncode or not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Image job failed (exit {result.returncode}). Check model and adapter compatibility.")
            if sd:
                from .capabilities import _png
                if not _png(str(path), (w, h)):
                    raise RuntimeError("Invalid SD output dimensions or PNG")
            verify_application((result.stdout + result.stderr).decode(errors="replace"), expected)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    if before:
        from .capabilities import _png
        try:
            if _png(str(path), (w, h)) and before == evidence.checkpoint(model):
                evidence.record(catalog.path.parent, before, adapters)
        except (OSError, ValueError):
            # Optional history must never invalidate a successful image.
            pass
    applied = [{k: a[k] for k in ("id", "strength", "trigger")} for a in adapters]
    recipe = dict(**options, prompt=prompt, width=w, height=h, seed=seed, steps=steps, guidance=guidance,
                  image_paths=refs, loras=[dict(id=a["id"], strength=a["strength"],
                                               use_trigger=bool(a["trigger"])) for a in adapters])
    return dict(type="image", path=str(path), mime_type="image/png", width=w, height=h,
                reference_count=len(refs), model=cfg.name, checkpoint=model, applied=applied, recipe=recipe)
