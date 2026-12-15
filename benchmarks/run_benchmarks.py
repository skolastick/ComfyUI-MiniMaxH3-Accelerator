"""Run the six README comparisons against a local ComfyUI server.

Use --case robot for one text-to-video comparison or --case all for the full set.
ComfyUI saves the renders. Measurements and development media go in benchmarks/out.
"""
from __future__ import annotations

import argparse
import asyncio
from collections.abc import Awaitable, Callable
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request
import uuid

import aiohttp

# ComfyUI's embedded Windows Python omits the script directory from sys.path.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_media as ev

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "out"
ASSETS_DIR = OUT_DIR / "developer-media"
CACHE_NODE_ID = "MiniMaxH3Accelerator"
PRESET_LABELS = {"balanced": "Balanced", "max_speed": "Max Speed"}

# A local runner can check the hardware before each submission, including warm-ups.
# Keep cooldown time out of the measured interval.
before_submit: Callable[[aiohttp.ClientSession, str, dict, str], Awaitable[None]] | None = None

# An installed checkout sits in custom_nodes. Portable Python lives beside ComfyUI.
DEFAULT_COMFY = (REPO_ROOT.parent.parent if REPO_ROOT.parent.name == "custom_nodes"
                 else Path(sys.executable).resolve().parents[1] / "ComfyUI")
COMFY_ROOT = Path(os.environ.get("COMFYUI_PATH", DEFAULT_COMFY))
COMFY_INPUT = COMFY_ROOT / "input"
COMFY_OUTPUT = COMFY_ROOT / "output"

# Verified installed models
REF2VA_MODEL = "minimaxH3INT8INT4_ref2vaINT8Pruned.safetensors"
FL2VA_MODEL = "minimaxH3INT8INT4_fl2vaINT8Pruned.safetensors"
TURBO_REF2VA_LORA = "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
TURBO_FL2VA_LORA = "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
H3_IMAGE_MODEL = "minimax_h3_image_pruned_int8_convrot.safetensors"
CLIP_MODEL = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
IMAGE_VAE = "minimax_h3_image_vae_fp16.safetensors"

# Public stock media inside ComfyUI/input/
STOCK_REF_IMG = "stock_person_ref.jpg"
STOCK_RED_CURLS = "stock_red_curls.jpg"
STOCK_VIDEO = "stock_man_video.mp4"
STOCK_VIDEO_90 = "stock_man_video_90f.mp4"
STOCK_SCENE_IMG = "stock_scene_frame.png"
STOCK_CYCLIST = "stock_cyclist_trail.jpg"
COAST_REFERENCES = ("stock_coastal_road.jpg", "stock_yellow_camper.jpg", "stock_retriever.jpg")
VIDEO_FRAMES = 90
CONTINUOUS_FRAMES = 107
PORTRAIT_W, PORTRAIT_H = 896, 1120

# Round the requested 0.48 MP, 16:9 and six seconds to the nearest native H3 sizes.
TEXT_W = 32 * round(math.sqrt(480_000 * 16 / 9) / 32)
TEXT_H = 32 * round(math.sqrt(480_000 * 9 / 16) / 32)
TEXT_FRAMES = 5 + 17 * round((6 * 24 - 5) / 17)

REF2VA_PROMPT = (
    "A realistic daylight video featuring the person from <Picture 1> walking naturally "
    "in the outdoor courtyard setting and camera pacing of <Video 1>. "
    "Audio: gentle outdoor city courtyard ambience, soft footsteps on pavement, light breeze. "
    "No text, subtitles, logos, or watermarks."
)

REF2VA_LONG_PROMPT = (
    "Replace the adult man in <Video 1> with the woman from <Picture 1> throughout the shot. "
    "Keep her smiling face and curly red hair visible from the first frame to the last. "
    "She wears a green short-sleeved shirt and light blue jeans. "
    "She walks toward the camera holding a child's hand on each side. "
    "Keep the two children, their clothes and toys, the sunlit courtyard and the camera movement from <Video 1>. "
    "Audio: gentle outdoor city courtyard ambience, soft footsteps on pavement, light breeze. "
    "No text, subtitles, logos, or watermarks."
)

FL2VA_PROMPT = (
    "Smooth natural handheld camera movement gently orbiting around the subject in daylight, "
    "natural facial motion, slight breeze moving hair, crisp cinematic detail. "
    "Audio: soft outdoor daylight ambience and gentle breeze. "
    "No text, subtitles, logos, or watermarks."
)

CONTINUOUS_PROMPT = (
    "A continuous uncut tracking shot of the subject walking forward along a sunlit city walkway, "
    "natural breathing and subtle head movement, steady camera motion, consistent lighting throughout. "
    "Audio: steady footsteps and soft outdoor ambience. "
    "No text, subtitles, logos, or watermarks."
)

TEXT_PROMPT = (
    "One continuous full-body shot on a wet cobblestone street. A woman in a bright red raincoat "
    "and white sneakers runs toward the camera, jumps into a shallow puddle, then keeps running. "
    "Water splashes out on both sides. The camera tracks backward, keeping her feet in frame. "
    "Audio: quick footsteps, one loud splash on landing, then footsteps again. No cuts, music, speech or text."
)

TURBO_I2V_PROMPT = (
    "Follow the mountain biker from behind in one continuous shot. The rider in the white jersey "
    "ducks under the low branch, leans into the right-hand bend and rides away between the ferns. "
    "The rear tire kicks a little loose dirt toward the camera. Keep both wheels in frame. "
    "Audio: tires crunch on dirt, the chain rattles over a root, leaves rustle. No music, speech or text."
)

IMAGE_EDIT_PROMPT = (
    "Place the person from <Picture 2> into the sunlit outdoor courtyard scene of <Picture 1>, "
    "matching the natural daylight, shadows, camera lens depth of field, and realistic photography style."
)

IMAGE_COAST_PROMPT = (
    "Turn the coastal road in <Picture 1> into a square travel photograph. Park the yellow and white camper van "
    "from <Picture 2> on the grassy shoulder to the left of the road, facing the camera at a slight angle. "
    "Place the golden retriever from <Picture 3> sitting in the grass just in front of the passenger-side headlight. "
    "Keep the dog's patterned bandana, the van's round headlights, white roof and chrome bumper. "
    "Show the full van and both front paws. Keep the sea on the left and the cliffs on the right. "
    "Match the cool daylight, shadows under the tires and reflections of the sky in the windshield. No people."
)

# Resolution, label, reference order and prompt for each six-step H3 Image graph.
IMAGE_CASES = {
    "image": ("4mp", 2048, "Two references", (STOCK_SCENE_IMG, STOCK_REF_IMG), IMAGE_EDIT_PROMPT),
    "image_coast": ("coast_16mp", 4096, "Three references", COAST_REFERENCES, IMAGE_COAST_PROMPT),
}
# Use the same coordinates for each pair. The upper crop includes the portrait's
# eyes and the lower crop includes the retriever and the chrome bumper.
IMAGE_DETAILS = {"image": (1/4, 1/16), "image_coast": (1/8, 7/16)}


def ensure_stock_scene_image():
    target = COMFY_INPUT / STOCK_SCENE_IMG
    if not target.exists():
        src = COMFY_INPUT / STOCK_VIDEO
        if not src.exists():
            raise FileNotFoundError(f"Missing stock video at {src}")
        ev.extract_first_frame(str(src), str(target))


def wait_server(server: str, timeout: int = 180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://{server}/object_info/{CACHE_NODE_ID}", timeout=3) as r:
                info = json.loads(r.read().decode())
                if CACHE_NODE_ID in info:
                    node = info[CACHE_NODE_ID]
                    print(f"Found {node['display_name']} ({CACHE_NODE_ID})", flush=True)
                    return node
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"ComfyUI server at {server} did not expose {CACHE_NODE_ID} within {timeout}s")


async def _run_prompt_async(server: str, prompt: dict, sample_nid: str, output_nid: str):
    client_id = str(uuid.uuid4())
    ws_url = f"ws://{server}/ws?clientId={client_id}"
    http_url = f"http://{server}/prompt"

    node_starts = {}
    node_times = {}
    step_times = []
    last_step_t = None

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(ws_url, max_msg_size=64 * 1024 * 1024) as ws:
            if before_submit is None and (OUT_DIR / "require_submission_check").exists():
                raise RuntimeError("This machine requires a preflight check. Use its guarded benchmark launcher.")
            if before_submit is not None:
                await before_submit(session, http_url, prompt, sample_nid)
            started = time.time()
            t_submit = time.perf_counter()
            async with session.post(http_url, json={"prompt": prompt, "client_id": client_id}) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"POST /prompt failed ({resp.status}): {await resp.text()}")
                prompt_id = (await resp.json())["prompt_id"]

            cur_node = None
            output_info = None
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                payload = json.loads(msg.data)
                mtype = payload.get("type")
                data = payload.get("data", {})
                if data.get("prompt_id") not in (None, prompt_id):
                    continue
                now = time.perf_counter()

                if mtype == "executing":
                    if cur_node is not None and cur_node in node_starts:
                        node_times[cur_node] = round(now - node_starts[cur_node], 4)
                    cur_node = data.get("node")
                    if cur_node is None:
                        break
                    node_starts[cur_node] = now
                    if cur_node == sample_nid:
                        last_step_t = now
                elif mtype == "progress" and cur_node == sample_nid:
                    val, mx = data.get("value", 0), data.get("max", 0)
                    if last_step_t is not None:
                        step_times.append([val, mx, round(now - last_step_t, 4)])
                    last_step_t = now
                elif mtype == "executed" and data.get("node") == output_nid:
                    output_info = data.get("output", {})
                elif mtype in ("execution_error", "execution_interrupted"):
                    raise RuntimeError(f"ComfyUI {mtype}: {json.dumps(data, indent=2)}")

            total_s = round(time.perf_counter() - t_submit, 4)

    media_path = None
    if output_info:
        for key in ("images", "videos", "gifs"):
            items = output_info.get(key)
            if items:
                item = items[0]
                sub = item.get("subfolder", "")
                fn = item["filename"]
                media_path = str((COMFY_OUTPUT / sub / fn) if sub else (COMFY_OUTPUT / fn))
                break

    if not media_path or not Path(media_path).is_file() or node_times.get(sample_nid, 0) <= 0:
        raise RuntimeError(f"{sample_nid} did not run or {output_nid} did not save local media. "
                           "Check COMFYUI_PATH and clear ComfyUI's execution cache before repeating the run.")
    return {
        "prompt_id": prompt_id,
        "start": started,
        "total_s": total_s,
        "sampling_s": round(node_times.get(sample_nid, 0.0), 4),
        "step_times": step_times,
        "node_times": node_times,
        "media_path": media_path,
    }


def run_prompt(server: str, prompt: dict, sample_nid: str, output_nid: str) -> dict:
    print(f"Running {sample_nid}", flush=True)
    result = asyncio.run(_run_prompt_async(server, prompt, sample_nid, output_nid))
    started = result.pop("start")
    # Keep successful measurements even if a later evaluation or prompt fails.
    with (OUT_DIR / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"sampler": sample_nid, "start": started, "end": time.time(), **result}) + "\n")
    return result


def first_step_warmup(prompt: dict, sample_nid: str, output_nid: str):
    """Run the first interval of the original sigma schedule and decode its denoised estimate."""
    sampler = prompt[sample_nid]["inputs"]
    prompt["first_step"] = {
        "class_type": "SplitSigmas",
        "inputs": {"sigmas": sampler["sigmas"], "step": 1},
    }
    sampler["sigmas"] = ["first_step", 0]
    return prompt, sample_nid, output_nid


def _attach_cache(prompt: dict, tag: str, model_ref: list, preset: str | None) -> list:
    if preset is None:
        return model_ref
    nid = f"cache_{tag}"
    prompt[nid] = {
        "class_type": CACHE_NODE_ID,
        "inputs": {"model": model_ref, "preset": PRESET_LABELS[preset]},
    }
    return [nid, 0]


def build_ref2va_prompt(
    tag: str,
    width: int = 1344,
    height: int = 768,
    length: int = VIDEO_FRAMES,
    steps: int = 20,
    sampler: str = "res_multistep",
    scheduler: str = "simple",
    seed: int = 424242,
    lora_name: str | None = None,
    preset: str | None = None,
    reference_video: str = STOCK_VIDEO,
):
    p = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": REF2VA_MODEL, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP_MODEL, "type": "minimax", "device": "default"}},
        "vvae": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "img": {"class_type": "LoadImage", "inputs": {
            "image": STOCK_RED_CURLS if reference_video == STOCK_VIDEO_90 else STOCK_REF_IMG,
        }},
        "vid": {"class_type": "LoadVideo", "inputs": {"file": reference_video}},
        "vcomp": {"class_type": "GetVideoComponents", "inputs": {"video": ["vid", 0]}},
        "cond": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "clip": ["clip", 0],
                "prompt": REF2VA_LONG_PROMPT if reference_video == STOCK_VIDEO_90 else REF2VA_PROMPT,
                "width": width,
                "height": height,
                "length": length,
                "ref_image_size": "match",
                "vae": ["vvae", 0],
                "audio_vae": ["avae", 0],
                "ref_images.ref_image_0": ["img", 0],
                "ref_videos.ref_video_0": ["vcomp", 0],
            },
        },
    }
    mref = ["unet", 0]
    if lora_name:
        p["lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": mref, "lora_name": lora_name, "strength_model": 1.0},
        }
        mref = ["lora", 0]
    mref = _attach_cache(p, tag, mref, preset)

    s_nid = f"sampler_{tag}"
    sv_nid = f"save_{tag}"
    p[f"noise_{tag}"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    p[f"ks_{tag}"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler}}
    p[f"sched_{tag}"] = {"class_type": "BasicScheduler", "inputs": {"model": mref, "scheduler": scheduler, "steps": steps, "denoise": 1.0}}
    p[f"guider_{tag}"] = {"class_type": "BasicGuider", "inputs": {"model": mref, "conditioning": ["cond", 0]}}
    p[s_nid] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": [f"noise_{tag}", 0],
            "guider": [f"guider_{tag}", 0],
            "sampler": [f"ks_{tag}", 0],
            "sigmas": [f"sched_{tag}", 0],
            "latent_image": ["cond", 1],
        },
    }
    p[f"vdec_{tag}"] = {"class_type": "VAEDecode", "inputs": {"samples": [s_nid, 1], "vae": ["vvae", 0]}}
    p[f"adec_{tag}"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": [s_nid, 1], "vae": ["avae", 0]}}
    p[f"cvideo_{tag}"] = {"class_type": "CreateVideo", "inputs": {"images": [f"vdec_{tag}", 0], "audio": [f"adec_{tag}", 0], "fps": 24.0}}
    p[sv_nid] = {"class_type": "SaveVideo", "inputs": {"video": [f"cvideo_{tag}", 0], "filename_prefix": f"video/pub_{tag}", "format": "auto", "codec": "auto"}}
    return p, s_nid, sv_nid


def build_fl2va_prompt(
    tag: str,
    width: int = PORTRAIT_W,
    height: int = PORTRAIT_H,
    length: int = VIDEO_FRAMES,
    steps: int = 20,
    sampler: str = "res_multistep",
    scheduler: str = "simple",
    seed: int = 424242,
    preset: str | None = None,
    use_context_windows: bool = False,
    turbo: bool = False,
):
    p = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": FL2VA_MODEL, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP_MODEL, "type": "minimax", "device": "default"}},
        "vvae": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "img": {"class_type": "LoadImage", "inputs": {"image": STOCK_REF_IMG}},
        "cond": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["clip", 0],
                "vae": ["vvae", 0],
                "prompt": CONTINUOUS_PROMPT if use_context_windows else FL2VA_PROMPT,
                "width": width,
                "height": height,
                "length": length,
                "first_frame": ["img", 0],
            },
        },
    }
    mref = ["unet", 0]
    if turbo:
        if use_context_windows:
            raise ValueError("The Turbo benchmark uses a single window.")
        p["img"]["inputs"]["image"] = STOCK_CYCLIST
        p["fit"] = {
            "class_type": "ImageScale",
            "inputs": {"image": ["img", 0], "upscale_method": "lanczos", "width": width,
                       "height": height, "crop": "center"},
        }
        p["cond"]["inputs"].update(first_frame=["fit", 0], prompt=TURBO_I2V_PROMPT)
        p["lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": mref, "lora_name": TURBO_FL2VA_LORA, "strength_model": 1.0},
        }
        mref = ["lora", 0]
    if use_context_windows:
        p["cw"] = {
            "class_type": "MiniMaxH3ContextWindows",
            "inputs": {
                "model": mref,
                "context_length": 56,
                "context_overlap": 22,
                "fuse_method": "pyramid",
                "freenoise": True,
                "split_conds_to_windows": False,
                "sequential_steps": 10,
                "carry_frames": 22,
            },
        }
        mref = ["cw", 0]
    mref = _attach_cache(p, tag, mref, preset)

    s_nid = f"sampler_{tag}"
    sv_nid = f"save_{tag}"
    p[f"noise_{tag}"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    p[f"ks_{tag}"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler}}
    p[f"sched_{tag}"] = {"class_type": "BasicScheduler", "inputs": {"model": mref, "scheduler": scheduler, "steps": steps, "denoise": 1.0}}
    p[f"guider_{tag}"] = {"class_type": "BasicGuider", "inputs": {"model": mref, "conditioning": ["cond", 0]}}
    p[s_nid] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": [f"noise_{tag}", 0],
            "guider": [f"guider_{tag}", 0],
            "sampler": [f"ks_{tag}", 0],
            "sigmas": [f"sched_{tag}", 0],
            "latent_image": ["cond", 1],
        },
    }
    p[f"vdec_{tag}"] = {"class_type": "VAEDecode", "inputs": {"samples": [s_nid, 1], "vae": ["vvae", 0]}}
    p[f"adec_{tag}"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": [s_nid, 1], "vae": ["avae", 0]}}
    p[f"cvideo_{tag}"] = {"class_type": "CreateVideo", "inputs": {"images": [f"vdec_{tag}", 0], "audio": [f"adec_{tag}", 0], "fps": 24.0}}
    p[sv_nid] = {"class_type": "SaveVideo", "inputs": {"video": [f"cvideo_{tag}", 0], "filename_prefix": f"video/pub_{tag}", "format": "auto", "codec": "auto"}}
    return p, s_nid, sv_nid


def build_text_prompt(tag: str, *, seed: int = 424242, sampler: str = "res_multistep", preset: str | None = None):
    """Use H3's text-only path on the same FL2VA checkpoint, without a first or last frame."""
    graph, sampler_id, save_id = build_fl2va_prompt(
        tag, width=TEXT_W, height=TEXT_H, length=TEXT_FRAMES, sampler=sampler, seed=seed, preset=preset,
    )
    del graph["img"]
    del graph["cond"]["inputs"]["first_frame"]
    graph["cond"]["inputs"]["prompt"] = TEXT_PROMPT
    return graph, sampler_id, save_id


def build_h3_image_prompt(
    tag: str,
    width: int = 1024,
    height: int = 1024,
    steps: int = 6,
    sampler: str = "euler",
    scheduler: str = "simple",
    seed: int = 424242,
    preset: str | None = None,
    image_case: str = "image",
):
    _, _, _, references, prompt = IMAGE_CASES[image_case]
    if STOCK_SCENE_IMG in references:
        ensure_stock_scene_image()
    p = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": H3_IMAGE_MODEL, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP_MODEL, "type": "minimax", "device": "default"}},
        "ivae": {"class_type": "VAELoader", "inputs": {"vae_name": IMAGE_VAE}},
        "cond": {
            "class_type": "MiniMaxH3ImageConditioning",
            "inputs": {
                "clip": ["clip", 0],
                "vae": ["ivae", 0],
                "prompt": prompt,
                "width": width,
                "height": height,
            },
        },
    }
    for index, filename in enumerate(references):
        image_id = f"img{index}"
        p[image_id] = {"class_type": "LoadImage", "inputs": {"image": filename}}
        p["cond"]["inputs"][f"images.image_{index}"] = [image_id, 0]
    mref = _attach_cache(p, tag, ["unet", 0], preset)

    s_nid = f"sampler_{tag}"
    sv_nid = f"save_{tag}"
    p[f"noise_{tag}"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    p[f"ks_{tag}"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler}}
    p[f"sched_{tag}"] = {"class_type": "BasicScheduler", "inputs": {"model": mref, "scheduler": scheduler, "steps": steps, "denoise": 1.0}}
    p[f"guider_{tag}"] = {"class_type": "BasicGuider", "inputs": {"model": mref, "conditioning": ["cond", 0]}}
    p[s_nid] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": [f"noise_{tag}", 0],
            "guider": [f"guider_{tag}", 0],
            "sampler": [f"ks_{tag}", 0],
            "sigmas": [f"sched_{tag}", 0],
            "latent_image": ["cond", 1],
        },
    }
    p[f"idec_{tag}"] = {"class_type": "VAEDecode", "inputs": {"samples": [s_nid, 1], "vae": ["ivae", 0]}}
    p[sv_nid] = {"class_type": "SaveImage", "inputs": {"images": [f"idec_{tag}", 0], "filename_prefix": f"pub_{tag}"}}
    return p, s_nid, sv_nid


COMPARISONS = ("robot", "zebra", "train", "drummer", "kayak", "coast")
COMPARISON_MODES = ("warm", "stock", "balanced", "max_speed")


def build_comparison(case: str, mode: str):
    """Match the published workflow, with one warm-up interval or a measured run."""
    if case not in COMPARISONS or mode not in COMPARISON_MODES:
        raise ValueError((case, mode))
    tag = f"release_{case}_{mode}"
    opts = {"preset": mode if mode in ("balanced", "max_speed") else None,
            "seed": 424243 if mode == "warm" else 424242}

    if case == "robot":
        graph, sample, output = build_text_prompt(tag, sampler="res_multistep", **opts)
    elif case == "coast":
        graph, sample, output = build_h3_image_prompt(
            tag, width=2048, height=2048, steps=6, sampler="euler", image_case="image_coast", **opts)
    elif case == "zebra":
        graph, sample, output = build_ref2va_prompt(tag, sampler="euler", **opts)
        graph["img"]["inputs"]["image"] = "stock_zebra_VK3KtCyziJg.jpg"
        graph["vid"]["inputs"]["file"] = "stock_horse_90f_20084214.mp4"
    elif case == "train":
        graph, sample, output = build_ref2va_prompt(
            tag, width=640, height=800, length=73, sampler="euler", **opts)
        del graph["vid"], graph["vcomp"], graph["cond"]["inputs"]["ref_videos.ref_video_0"]
        graph["img"]["inputs"]["image"] = "stock_train_portrait.jpg"
    else:
        turbo = case == "drummer"
        w, h = (896, 1120) if turbo else (1344, 768)
        graph, sample, output = build_fl2va_prompt(
            tag, width=w, height=h, length=90 if turbo else 107,
            sampler="euler" if turbo else "res_multistep", steps=8 if turbo else 20,
            turbo=turbo, use_context_windows=not turbo, **opts)
        graph["img"]["inputs"]["image"] = f"stock_{case}.jpg"
        graph["fit"] = {"class_type": "ImageScale", "inputs": {
            "image": ["img", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"}}
        graph["cond"]["inputs"]["first_frame"] = ["fit", 0]

    # Keep one copy of each prompt shared by the UI and command-line workflows.
    path = REPO_ROOT / "example_workflows" / f"{case}.json"
    workflow = json.loads(path.read_text(encoding="utf-8"))
    conditioning, = (n for n in workflow["nodes"] if n["type"] == graph["cond"]["class_type"])
    graph["cond"]["inputs"]["prompt"] = conditioning["widgets_values"][0]
    if mode == "warm":
        return first_step_warmup(graph, sample, output)
    return graph, sample, output


def run_comparisons(server: str, case: str):
    """Save new measurements privately. A repeat run never replaces the published results."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in COMPARISONS if case == "all" else (case,):
        results = {}
        for mode in COMPARISON_MODES:
            row = run_prompt(server, *build_comparison(name, mode))
            if mode != "warm":
                results[mode] = row
                print(f"{name} {mode}: {row['sampling_s']} s", flush=True)
        path = OUT_DIR / f"comparison_{name}.json"
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def comparison_labels(base_res: dict, cand_res: dict, preset: str) -> tuple[str, str]:
    speedup = base_res["sampling_s"] / cand_res["sampling_s"]
    return (
        f"Without Node (Baseline)  |  {base_res['sampling_s']:.1f}s sampling",
        f"With Node ({PRESET_LABELS[preset]})  |  {cand_res['sampling_s']:.1f}s  |  {speedup:.2f}x speed",
    )


def eval_video_run(
    base_res: dict,
    cand_res: dict,
    sheet_path: Path,
    video_path: Path,
    title: str,
    preset_label: str,
    widescreen: bool = False,
) -> dict:
    first = ev.load_video_and_audio(base_res["media_path"])
    second = ev.load_video_and_audio(cand_res["media_path"])
    metrics = ev.video_metrics(first, second)
    v0, v1 = first[0], second[0]
    left, right = comparison_labels(base_res, cand_res, preset_label)
    ev.make_video_comparison_sheet(v0, v1, str(sheet_path), title=title, left_label=left, right_label=right,
                                   widescreen=widescreen)
    ev.make_side_by_side_video(
        v0,
        v1,
        str(video_path),
        left_label=left,
        right_label=right,
        audio_source_path=cand_res["media_path"],
        baseline_audio_path=base_res["media_path"],
        widescreen=widescreen,
    )
    return {
        **metrics,
        "sheet": str(sheet_path),
        "video": str(video_path),
    }


def eval_image_run(base_res: dict, cand_res: dict, sheet_path: Path, title: str, preset_label: str,
                   *, detail_origin: tuple[float, float] = (0.25, 0.25)) -> dict:
    bi = ev.load_image(base_res["media_path"])
    ci = ev.load_image(cand_res["media_path"])
    if bi.shape != ci.shape:
        raise ValueError(f"Different image shapes: {bi.shape}, {ci.shape}")
    left, right = comparison_labels(base_res, cand_res, preset_label)
    ev.make_image_comparison_sheet(
        bi,
        ci,
        str(sheet_path),
        title=title,
        left_label=left,
        right_label=right,
        detail_origin=detail_origin,
    )
    return {
        "psnr": round(ev.compute_psnr(bi, ci), 2),
        "ssim": round(ev.compute_ssim(bi, ci), 4),
        "sheet": str(sheet_path),
    }


def run_reference_case(server: str, *, turbo: bool, long_ref: bool, sampler: str) -> tuple[str, dict]:
    """Warm each checkpoint and reference length independently before timing its baseline."""
    steps = 8 if turbo else 20
    key = "turbo8_ref2va" if turbo else "ref2va_20step"
    label = "MiniMax H3 Ref2VA Turbo" if turbo else "MiniMax H3 Ref2VA"
    tag = "b3" if turbo else "b1"
    if long_ref:
        tag += "_ref90"
        key += "_ref90"
    stem = ("bench3_" if turbo else "bench1_") + key
    reference = STOCK_VIDEO_90 if long_ref else STOCK_VIDEO
    ref_length = 90 if long_ref else 48
    sampler = "euler" if turbo else sampler
    kwargs = dict(steps=steps, sampler=sampler, reference_video=reference,
                  lora_name=TURBO_REF2VA_LORA if turbo else None)
    title = (f"{label}   |   1344 x 768   |   {ref_length} input, {VIDEO_FRAMES} output frames"
             f"   |   {steps} steps   |   {sampler}")
    print(f"\n=== {title} ===", flush=True)
    warmup = build_ref2va_prompt(f"{tag}_warm", seed=424243, preset=None if long_ref else "balanced", **kwargs)
    if long_ref:
        warmup = first_step_warmup(*warmup)
    run_prompt(server, *warmup)
    rows = {}
    for name in ("baseline", "balanced", "max_speed"):
        preset = None if name == "baseline" else name
        row = run_prompt(server, *build_ref2va_prompt(f"{tag}_{name}", seed=424242, preset=preset, **kwargs))
        if preset:
            base = rows["baseline"]
            row["metrics"] = eval_video_run(base, row, ASSETS_DIR / f"{stem}_{name}.png",
                                            ASSETS_DIR / f"{stem}_{name}.mp4", title, preset)
            row["sampling_speedup"] = round(base["sampling_s"] / row["sampling_s"], 2)
            row["total_speedup"] = round(base["total_s"] / row["total_s"], 2)
        rows[name] = row
        print(f"  {tag}_{name}: samp={row['sampling_s']}s total={row['total_s']}s "
              f"speedup={row.get('sampling_speedup', 1.0)}x metrics={row.get('metrics')}", flush=True)
    poster = ASSETS_DIR / f"{stem}_grid.png" if long_ref and not turbo else None
    portrait = STOCK_RED_CURLS if long_ref else STOCK_REF_IMG
    ev.make_ref2va_grid(rows, COMFY_INPUT / reference, COMFY_INPUT / portrait,
                        ASSETS_DIR / f"{stem}_grid.mp4", label, steps, poster_path=poster)
    return key, rows


def run_suite(server: str, case: str, sampler: str):
    if case == "all" or case in COMPARISONS:
        return run_comparisons(server, case)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUT_DIR / f"results_{case}.json"
    all_results = {}

    if case in ("ref2va", "turbo", "smoke"):
        ev.check_reference(COMFY_INPUT / STOCK_VIDEO, 48)
    if case in ("ref2va90", "turbo90"):
        ev.check_reference(COMFY_INPUT / STOCK_VIDEO_90, 90)
    for name in ("ref2va", "ref2va90"):
        if case == name:
            key, rows = run_reference_case(server, turbo=False, long_ref=name.endswith("90"), sampler=sampler)
            all_results[key] = rows

    for mode, tag, group, stem, title in (
        ("fl2va", "b2a_portrait", "fl2va_i2v", "bench2a_fl2va_i2v", "MiniMax H3 FL2VA"),
        ("continuous", "b2b", "continuous_cw", "bench2b_continuous_cw", "MiniMax H3 FL2VA, sequential windows"),
        ("text", "b5", "text_to_video", "bench5_text_to_video", "MiniMax H3 text to video"),
        ("turbo_i2v", "b3_i2v", "turbo8_i2v", "bench3_turbo8_i2v", "MiniMax H3 FL2VA Turbo"),
    ):
        if case != mode:
            continue
        windows = mode == "continuous"
        steps = 8 if mode == "turbo_i2v" else 20
        mode_sampler = "euler" if mode == "turbo_i2v" else sampler
        if mode == "text":
            width, height, length = TEXT_W, TEXT_H, TEXT_FRAMES
            builder, kwargs = build_text_prompt, {}
        else:
            width, height = PORTRAIT_W, PORTRAIT_H
            length = CONTINUOUS_FRAMES if windows else VIDEO_FRAMES
            builder, kwargs = build_fl2va_prompt, dict(length=length, use_context_windows=windows,
                                                        steps=steps, turbo=mode == "turbo_i2v")
        heading = f"{title}   |   {width} x {height}   |   {length} frames   |   {steps} steps   |   {mode_sampler}"
        print(f"\n=== {heading} ===", flush=True)
        quick_warmup = mode == "turbo_i2v"
        warmup = builder(f"{tag}_warm", sampler=mode_sampler, seed=424243,
                         preset=None if quick_warmup else "balanced", **kwargs)
        if quick_warmup:
            warmup = first_step_warmup(*warmup)
        run_prompt(server, *warmup)
        rows = {}
        for name in ("baseline", "balanced", "max_speed"):
            preset = None if name == "baseline" else name
            graph = builder(f"{tag}_{name}", sampler=mode_sampler, seed=424242, preset=preset, **kwargs)
            row = run_prompt(server, *graph)
            if preset:
                base = rows["baseline"]
                row["metrics"] = eval_video_run(base, row, ASSETS_DIR / f"{stem}_{name}.png",
                                                ASSETS_DIR / f"{stem}_{name}.mp4", heading, preset,
                                                widescreen=mode == "text")
                row["sampling_speedup"] = round(base["sampling_s"] / row["sampling_s"], 2)
                row["total_speedup"] = round(base["total_s"] / row["total_s"], 2)
            rows[name] = row
            print(f"  {tag}_{name}: samp={row['sampling_s']}s total={row['total_s']}s "
                  f"speedup={row.get('sampling_speedup', 1.0)}x metrics={row.get('metrics')}", flush=True)
        all_results[group] = rows
        ev.make_three_way_comparison(rows, ASSETS_DIR / f"{stem}_three_way.mp4", title, length, (width, height),
                                     steps=steps)

    for name in ("turbo", "turbo90"):
        if case == name:
            key, rows = run_reference_case(server, turbo=True, long_ref=name.endswith("90"), sampler=sampler)
            all_results[key] = rows

    for mode, (label, side, description, _, _) in IMAGE_CASES.items():
        if case != mode:
            continue
        title = f"MiniMax H3 Image   |   {description}   |   {side} x {side}   |   6 steps   |   Euler"
        print(f"\n=== {title} ===", flush=True)
        kwargs = dict(width=side, height=side, steps=6, sampler="euler", image_case=mode)
        warmup = build_h3_image_prompt(f"b4_{label}_warm", seed=424243, **kwargs)
        run_prompt(server, *first_step_warmup(*warmup))
        rows = {}
        for name in ("baseline", "balanced", "max_speed"):
            preset = None if name == "baseline" else name
            graph = build_h3_image_prompt(f"b4_{label}_{name}", seed=424242, preset=preset, **kwargs)
            row = run_prompt(server, *graph)
            if preset:
                base = rows["baseline"]
                sheet = ASSETS_DIR / f"bench4_h3_image_{label}_{name}.png"
                row["metrics"] = eval_image_run(base, row, sheet, title, name, detail_origin=IMAGE_DETAILS[mode])
                row["sampling_speedup"] = round(base["sampling_s"] / row["sampling_s"], 2)
                row["total_speedup"] = round(base["total_s"] / row["total_s"], 2)
            rows[name] = row
            print(f"  b4_{label}_{name}: samp={row['sampling_s']}s total={row['total_s']}s "
                  f"speedup={row.get('sampling_speedup', 1.0)}x metrics={row.get('metrics')}", flush=True)
        all_results.setdefault("h3_image", {})[label] = rows

    if case == "smoke":
        print("\n=== Sampler smoke checks (864x480, 22 frames, 8 steps) ===", flush=True)
        run_prompt(server, *build_ref2va_prompt("smoke_warm", width=864, height=480, length=22,
                                                 steps=8, seed=424243, preset="balanced"))
        smoke = {}
        for sm in ("res_multistep", "euler", "er_sde", "seeds_2"):
            rows = {}
            for name, preset in (("baseline", None), ("balanced", "balanced")):
                p, s, sv = build_ref2va_prompt(f"smoke_{sm}_{name}", width=864, height=480,
                                               length=22, steps=8, sampler=sm, seed=424242, preset=preset)
                r = run_prompt(server, p, s, sv)
                rows[name] = r
                print(f"  smoke_{sm}_{name}: OK samp={r['sampling_s']}s", flush=True)
            rows["balanced"]["sampling_speedup"] = round(rows["baseline"]["sampling_s"] / rows["balanced"]["sampling_s"], 2)
            rows["balanced"]["total_speedup"] = round(rows["baseline"]["total_s"] / rows["balanced"]["total_s"], 2)
            smoke[sm] = rows
        all_results["sampler_smoke"] = smoke

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {results_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8899")
    ap.add_argument("--case", default="all", choices=[
        "all", *COMPARISONS, "ref2va", "ref2va90", "fl2va", "continuous", "text",
        "turbo_i2v", "turbo", "turbo90", *IMAGE_CASES, "smoke"],
        help="all runs the six README comparisons. Other development checks run only by name.")
    ap.add_argument("--sampler", choices=["res_multistep", "euler"],
                    help="Override the sampler for development checks only.")
    args = ap.parse_args()
    published = args.case == "all" or args.case in COMPARISONS
    if published and args.sampler:
        ap.error("The README comparisons use the sampler from each workflow.")
    wait_server(args.server)
    run_suite(args.server, args.case, args.sampler or "res_multistep")
