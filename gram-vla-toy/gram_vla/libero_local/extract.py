"""Frozen Qwen2.5-VL features via MLX.

The public language-model call returns logits. This module calls the inner
stack, whose last operation is the final RMSNorm, and reads the last position
of the input prefix. It refuses to run unless those attributes are present.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from gram_vla.libero_local.shards import existing_ids, write_shard

MODEL_IDS = {
    "3b": "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
    "7b": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
}


def hidden_from_loaded(model, input_ids, pixel_values, image_grid_thw, mask) -> tuple[np.ndarray, int]:
    """One vector, after the final language norm and before the vocabulary head."""
    language = getattr(model, "language_model", None)
    inner = getattr(language, "model", None)
    if inner is None or not hasattr(inner, "norm") or not hasattr(inner, "layers"):
        raise RuntimeError("loaded model does not expose language_model.model.norm")
    embeds = model.get_input_embeddings(
        input_ids,
        pixel_values,
        image_grid_thw=image_grid_thw,
        mask=mask,
    )
    position_ids = getattr(language, "_position_ids", None)
    hidden = inner(
        input_ids,
        inputs_embeds=embeds.inputs_embeds,
        mask=mask,
        position_ids=position_ids,
    )
    import mlx.core as mx

    mx.eval(hidden)
    if hidden.ndim != 3:
        raise RuntimeError(f"expected (batch, time, dim) hidden states, got {hidden.shape}")
    if int(hidden.shape[-1]) == int(getattr(model.config, "vocab_size", -1)):
        raise RuntimeError("extractor returned vocabulary logits, not hidden states")
    expected = int(model.language_model.args.hidden_size)
    if int(hidden.shape[-1]) != expected:
        raise RuntimeError(f"hidden dim {hidden.shape[-1]} != config {expected}")
    mask_row = np.array(mask[0]).reshape(-1)
    valid = np.flatnonzero(mask_row > 0)
    if valid.size == 0:
        raise RuntimeError("attention mask has no real tokens")
    last = int(valid[-1])
    ids = np.array(input_ids[0]).reshape(-1)
    image_token = int(model.config.image_token_id)
    visual = int(np.sum(ids[: last + 1] == image_token))
    if visual < 1:
        raise RuntimeError("the read position does not see an image token")
    if last + 1 <= visual:
        raise RuntimeError("the prefix has no text token after the image")
    row = np.array(hidden[0, last].astype(mx.float32))
    if not np.isfinite(row).all():
        raise RuntimeError("hidden state is not finite")
    return row, visual


def write_profile(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def smoke_without_weights(out: Path, reason: str) -> dict:
    payload = {"status": "blocked", "reason": reason, "elapsed_sec": None}
    write_profile(out / "profile.json", payload)
    return payload


def cache_status(root: Path) -> dict:
    ids = existing_ids(root) if Path(root).exists() else set()
    return {"n": len(ids), "root": str(root)}


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def _groups(manifest: np.lib.npyio.NpzFile) -> dict[int, np.ndarray]:
    groups: dict[int, list[int]] = {}
    for index, episode in enumerate(manifest["episode_id"].tolist()):
        groups.setdefault(int(episode), []).append(index)
    return {episode: np.asarray(indexes, dtype=np.int64) for episode, indexes in groups.items()}


def _pick(manifest, indexes: np.ndarray, fraction: float) -> int:
    frames = manifest["frame_id"][indexes]
    target = np.quantile(frames, fraction)
    return int(indexes[np.argmin(np.abs(frames - target))])


def extraction_plan(manifest: np.lib.npyio.NpzFile) -> dict:
    """One frame, then 32 spread across tasks, then a 512-frame smoke list.

    The smoke list is not the research cache. Research ids are written only
    after the measured step time.
    """
    groups = _groups(manifest)
    by_episode = {
        int(episode): {
            "task": int(manifest["task_id"][indexes[0]]),
            "split": str(manifest["split"][indexes[0]]),
        }
        for episode, indexes in groups.items()
    }
    val_eps = sorted(ep for ep, meta in by_episode.items() if meta["split"] == "val")
    pilot_episode = val_eps[0]
    pilot_1 = _pick(manifest, groups[pilot_episode], 0.5)
    tasks = sorted({meta["task"] for meta in by_episode.values()})
    buckets = {task: [] for task in tasks}
    for episode, meta in sorted(by_episode.items()):
        rank = {"val": 0, "test": 1, "train": 2}[meta["split"]]
        buckets[meta["task"]].append((rank, episode))
    for task in buckets:
        buckets[task].sort()
    chosen = [pilot_episode]
    while len(chosen) < 32:
        grew = False
        for task in tasks:
            for _rank, episode in buckets[task]:
                if episode not in chosen:
                    chosen.append(episode)
                    grew = True
                    break
            if len(chosen) == 32:
                break
        if not grew:
            break
    pilot_32 = [_pick(manifest, groups[episode], 0.5) for episode in chosen]
    smoke_rows = []
    for episode in sorted(groups, key=lambda ep: ({"val": 0, "test": 1, "train": 2}[by_episode[ep]["split"]], by_episode[ep]["task"], ep)):
        smoke_rows.append(_pick(manifest, groups[episode], 0.25))
        smoke_rows.append(_pick(manifest, groups[episode], 0.75))
        if len(smoke_rows) >= 512:
            break
    def row_id(index: int) -> str:
        return f"{int(manifest['episode_id'][index])}:{int(manifest['frame_id'][index])}"
    return {
        "pilot_1": [row_id(pilot_1)],
        "pilot_32": [row_id(index) for index in pilot_32],
        "smoke": [row_id(index) for index in smoke_rows[:512]],
        "tasks_in_pilot_32": sorted({by_episode[episode]["task"] for episode in chosen}),
    }


def research_ids(manifest: np.lib.npyio.NpzFile, median_sec: float, budget_sec: float) -> list[str]:
    """Held-out episodes first, two frames each, inside the time budget."""
    if median_sec <= 0:
        raise ValueError("median step time is not measured")
    groups = _groups(manifest)
    meta = []
    for episode, indexes in groups.items():
        meta.append(
            (
                {"val": 0, "test": 1, "train": 2}[str(manifest["split"][indexes[0]])],
                int(manifest["task_id"][indexes[0]]),
                episode,
                indexes,
            )
        )
    meta.sort()
    per_episode = 2
    limit = max(1, int(budget_sec // (median_sec * per_episode)))
    picked = []
    for _split, _task, episode, indexes in meta[:limit]:
        for fraction in (0.25, 0.75):
            index = _pick(manifest, indexes, fraction)
            picked.append(f"{episode}:{int(manifest['frame_id'][index])}")
    return picked


def decode_frame(source: Path, image_ref: str, dest: Path) -> None:
    video, stamp = image_ref.split("#", 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    import subprocess
    completed = subprocess.run(
        [
            "ffmpeg", "-y", "-ss", stamp, "-i", str(source / video),
            "-frames:v", "1", "-q:v", "2", str(dest),
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or not dest.exists():
        raise RuntimeError(completed.stderr[-400:])


def _swap_used_mib() -> float | None:
    import subprocess
    try:
        text = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    for token in text.replace("=", " ").split():
        if token.endswith("M") and token[:-1].replace(".", "", 1).isdigit():
            # The first size is total, the second is used.
            pass
    parts = text.split("used =")
    if len(parts) < 2:
        return None
    used = parts[1].split()[0]
    if used.endswith("M"):
        return float(used[:-1])
    if used.endswith("G"):
        return float(used[:-1]) * 1024
    return None


def _rss_mib() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _lookup(manifest, wanted: list[str]) -> list[tuple[str, str, str]]:
    index = {
        f"{int(episode)}:{int(frame)}": i
        for i, (episode, frame) in enumerate(zip(manifest["episode_id"], manifest["frame_id"], strict=True))
    }
    rows = []
    for row_id in wanted:
        position = index[row_id]
        rows.append((row_id, str(manifest["image_ref"][position]), str(manifest["instruction"][position])))
    return rows


def _sanity(model, processor, rows, frames: Path, prompt_for) -> dict:
    """Repeat the same pair, then swap the image and the instruction."""
    first = rows[0]
    other = next(row for row in rows[1:] if row[2] != first[2])
    image_a = frames / f"{first[0].replace(':', '_')}.jpg"
    image_b = frames / f"{other[0].replace(':', '_')}.jpg"
    base, _ = _forward(model, processor, image_a, prompt_for(first[2]))
    again, _ = _forward(model, processor, image_a, prompt_for(first[2]))
    swapped_image, _ = _forward(model, processor, image_b, prompt_for(first[2]))
    swapped_text, _ = _forward(model, processor, image_a, prompt_for(other[2]))
    return {
        "repeat_max_abs": float(np.max(np.abs(base - again))),
        "image_swap_l2": float(np.linalg.norm(base - swapped_image)),
        "instruction_swap_l2": float(np.linalg.norm(base - swapped_text)),
    }


def write_subset(manifest_path: Path, ids: set[str], dest: Path) -> int:
    manifest = np.load(manifest_path, allow_pickle=True)
    keys = list(manifest.files)
    row_key = manifest["episode_id"]
    keep = np.array(
        [
            f"{int(episode)}:{int(frame)}" in ids
            for episode, frame in zip(manifest["episode_id"], manifest["frame_id"], strict=True)
        ]
    )
    payload = {}
    for key in keys:
        value = manifest[key]
        if getattr(value, "shape", ())[:1] == row_key.shape[:1]:
            payload[key] = value[keep]
        else:
            payload[key] = value
    payload["n_rows"] = np.int64(int(keep.sum()))
    np.savez_compressed(dest, **payload)
    return int(keep.sum())


def _forward(model, processor, image_path: Path, prompt: str):
    from mlx_vlm.utils import prepare_inputs
    inputs = prepare_inputs(
        processor,
        images=[str(image_path)],
        prompts=[prompt],
        image_token_index=int(model.config.image_token_id),
    )
    if "pixel_values" not in inputs or "attention_mask" not in inputs:
        raise RuntimeError(f"processor inputs missing image fields: {sorted(inputs)}")
    return hidden_from_loaded(
        model,
        inputs["input_ids"],
        inputs["pixel_values"],
        inputs.get("image_grid_thw"),
        inputs["attention_mask"],
    )


def run_extraction(cfg: dict, stage: str) -> dict:
    """stage is pilot, smoke, or research. Research refuses to start without a profile."""
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    contract = json.loads(Path(cfg["contract_json"]).read_text())
    if contract["status"] != "accepted":
        raise RuntimeError("action contract is not accepted")
    manifest = np.load(Path(cfg["manifest_dir"]) / "manifest.npz", allow_pickle=True)
    plan_path = Path(cfg["manifest_dir"]) / "extract_plan.json"
    if plan_path.exists() and stage != "pilot":
        plan = json.loads(plan_path.read_text())
    else:
        plan = extraction_plan(manifest)
        plan_path.write_text(json.dumps(plan, indent=2))
    out = Path(cfg["feature_root"]) / "3b"
    frames = Path(cfg["manifest_dir"]).parent / "frames"
    source = Path(cfg["source_dir"])
    if stage == "pilot":
        wanted = plan["pilot_1"] + [row for row in plan["pilot_32"] if row not in plan["pilot_1"]]
    elif stage == "smoke":
        wanted = plan["smoke"]
    elif stage == "research":
        profile = json.loads((out / "profile.json").read_text())
        if "median_forward_sec" not in profile or profile["median_forward_sec"] is None:
            raise RuntimeError("research extraction needs the measured 32-frame step time")
        median = float(profile["median_forward_sec"])
        wanted = research_ids(manifest, median, float(cfg["extract_budget_sec"]))
        (Path(cfg["manifest_dir"]) / "research_ids.json").write_text(
            json.dumps({"ids": wanted, "median_forward_sec": median, "budget_sec": cfg["extract_budget_sec"]}, indent=2)
        )
    else:
        raise ValueError(stage)
    rows = _lookup(manifest, wanted)
    for row_id, image_ref, _instruction in rows:
        decode_frame(source, image_ref, frames / f"{row_id.replace(':', '_')}.jpg")
    swap_before_load = _swap_used_mib()
    (model, processor), load_sec = timed(lambda: load(MODEL_IDS["3b"]))
    swap_after_load = _swap_used_mib()
    quant = getattr(model.config, "quantization", None)
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = int(cfg["max_pixels"])
    prompt_cache: dict[str, str] = {}

    def prompt_for(instruction: str) -> str:
        if instruction not in prompt_cache:
            prompt_cache[instruction] = apply_chat_template(
                processor, model.config, instruction, num_images=1, add_generation_prompt=True
            )
        return prompt_cache[instruction]

    sanity = _sanity(model, processor, rows, frames, prompt_for)
    print(json.dumps({"sanity": sanity}), flush=True)
    done = existing_ids(out) if out.exists() else set()
    pending = [(row_id, instruction) for row_id, _ref, instruction in rows if row_id not in done]
    times = []
    visual_tokens = None
    batch_ids: list[str] = []
    batch_rows: list[np.ndarray] = []
    stopped = None
    for row_id, instruction in pending:
        image = frames / f"{row_id.replace(':', '_')}.jpg"
        (vector, visual), elapsed = timed(lambda image=image, instruction=instruction: _forward(model, processor, image, prompt_for(instruction)))
        times.append(elapsed)
        visual_tokens = visual
        batch_ids.append(row_id)
        batch_rows.append(vector)
        if len(batch_ids) == 32:
            write_shard(out, batch_ids, np.stack(batch_rows), origin="qwen")
            batch_ids, batch_rows = [], []
            swap_now = _swap_used_mib()
            print(
                f"shard {len(times)} swap {swap_now} median {float(np.median(times)):.3f}s",
                flush=True,
            )
            if (
                swap_after_load is not None
                and swap_now is not None
                and swap_now > swap_after_load + 256
            ):
                stopped = "swap grew by more than 256 MiB after the model was loaded"
                break
    if batch_ids and stopped is None:
        write_shard(out, batch_ids, np.stack(batch_rows), origin="qwen")
    payload = {
        "status": "stopped" if stopped else ("pilot-ok" if stage == "pilot" else "extracted"),
        "stage": stage,
        "reason": stopped,
        "model": MODEL_IDS["3b"],
        "load_sec": load_sec,
        "n_forward": len(times),
        "first_forward_sec": times[0] if times else None,
        "median_forward_sec": float(np.median(times)) if times else None,
        "rss_mib": _rss_mib(),
        "swap_before_load_mib": swap_before_load,
        "swap_after_load_mib": swap_after_load,
        "swap_after_mib": _swap_used_mib(),
        "sanity": sanity,
        "visual_tokens": visual_tokens,
        "hidden_dim": int(model.language_model.args.hidden_size),
        "quantization": quant if isinstance(quant, (dict, type(None))) else str(quant),
        "max_pixels": int(cfg["max_pixels"]),
        "mlx": None,
    }
    try:
        import importlib.metadata
        import mlx
        payload["mlx"] = getattr(mlx, "__version__", None)
        payload["mlx_vlm"] = importlib.metadata.version("mlx-vlm")
    except importlib.metadata.PackageNotFoundError:
        payload["mlx_vlm"] = None
    if stage == "pilot":
        write_profile(out / "profile.json", payload)
    else:
        write_profile(out / f"{stage}.json", payload)
        kept = write_subset(
            Path(cfg["manifest_dir"]) / "manifest.npz",
            existing_ids(out),
            Path(cfg["manifest_dir"]) / "subset.npz",
        )
        payload["subset_rows"] = kept
    return payload
