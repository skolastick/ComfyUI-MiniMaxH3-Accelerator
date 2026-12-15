"""Optional head-to-head tests with xmarre's Spectrum MiniMax H3 v0.2.30.

Use the same server as run_benchmarks.py. This script never installs custom nodes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.request

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_benchmarks as bench
import eval_media as media

SPECTRUM_ID = "SpectrumApplyMiniMaxH3"
SPECTRUM_PROMPT = (
    "A single continuous medium shot at a busy night market. A woman in a red apron stands behind "
    "a street food stall. She flicks a black wok once, tossing a bundle of noodles high into the air. "
    "A bright orange flame flares underneath as the noodles fall back into the pan. She looks at the "
    'camera, smiles and says in English, "Order up!" Keep her face, both hands and the wok in frame. '
    "Audio: steady sizzling, a brief whoosh of flame, one clear female voice, soft crowd chatter behind her. "
    "No music, subtitles or cuts."
)
# Pin every setting so an upstream change to widget defaults is visible.
SPECTRUM_DEFAULTS = {
    "enabled": True, "blend_weight": 0.5, "degree": 1, "ridge_lambda": 0.1,
    "window_size": 2.0, "flex_window": 0.75, "warmup_steps": 1, "tail_actual_steps": 1,
    "max_history": 8, "debug": False, "history_storage": "system_ram",
    "bootstrap_first_forecast": True, "anchor_residual_feedback": False,
    "selective_rollback_correction": False, "offline_smoothing_replay": True,
    "audio_blend_weight": 0.0, "offline_archive_storage": "system_ram",
    "model_aware_mode": "off", "model_aware_risk_threshold": 0.65,
    "model_aware_trust_shrinkage": False, "model_aware_replay_generic_correction": False,
    "generic_correction_mode": "coordinate_rls", "generic_correction_limiter": "hard_clip",
    "generic_correction_limit": 0.4, "generic_correction_attenuation": "no_attenuation",
    "sa_pece_forecast_policy": "balanced",
}

# This order also determines the top and bottom rows in the text-to-video grid.
MODES = {"reference": ("spectrum", "balanced"), "text": ("baseline", "spectrum", "balanced", "max_speed")}
STEMS = {"reference": "bench6_spectrum_vs_balanced_ref2va", "text": "bench6_spectrum_text_four_way"}
LABELS = {
    "baseline": "Stock H3 · no cache", "spectrum": "Spectrum",
    "balanced": "Accelerator · Balanced", "max_speed": "Accelerator · Max Speed",
}


def check_spectrum(server):
    with urllib.request.urlopen(f"http://{server}/object_info/{SPECTRUM_ID}", timeout=10) as response:
        entry = json.load(response).get(SPECTRUM_ID)
    if entry is None:
        raise RuntimeError("This optional comparison requires xmarre's ComfyUI-Spectrum-MiniMax-H3.")
    defaults = {
        name: field[1]["default"]
        for group in ("required", "optional")
        for name, field in entry["input"].get(group, {}).items()
        if name != "model"
    }
    if defaults != SPECTRUM_DEFAULTS:
        raise RuntimeError("Spectrum's defaults differ from v0.2.30. Check the installed version.")


def build_prompt(case, mode):
    if mode != "warm" and mode not in MODES[case]:
        raise ValueError(f"Unknown comparison {case}/{mode}")
    tag = f"b6_{case}_{mode}"
    seed = 424244 if mode == "warm" else 424242
    preset = mode if mode in bench.PRESET_LABELS else None
    if case == "reference":
        graph, sampler, save = bench.build_ref2va_prompt(
            tag, reference_video=bench.STOCK_VIDEO_90, seed=seed, preset=preset,
        )
    else:
        graph, sampler, save = bench.build_text_prompt(tag, seed=seed, preset=preset)
        graph["cond"]["inputs"]["prompt"] = SPECTRUM_PROMPT
    if mode == "warm":
        return bench.first_step_warmup(graph, sampler, save)
    if mode == "spectrum":
        # Keep Spectrum separate. Both Accelerator presets already include forecasting.
        source = graph[f"guider_{tag}"]["inputs"]["model"]
        graph["spectrum"] = {
            "class_type": SPECTRUM_ID,
            "inputs": {**SPECTRUM_DEFAULTS, "model": source, "debug": True},
        }
        for node in ("guider", "sched"):
            graph[f"{node}_{tag}"]["inputs"]["model"] = ["spectrum", 0]
    return graph, sampler, save


def render(server, case, *, preload=True):
    """Time the complete sampler node, including Spectrum's offline replay."""
    check_spectrum(server)
    bench.OUT_DIR.mkdir(parents=True, exist_ok=True)
    file = bench.OUT_DIR / f"results_spectrum_{case}_accelerator.json"
    if preload:
        bench.run_prompt(server, *build_prompt(case, "warm"))
    results = {}
    for mode in MODES[case]:
        row = bench.run_prompt(server, *build_prompt(case, mode))
        results[mode] = row
        file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"{case} {mode} sampled in {row['sampling_s']:.4f} s", flush=True)
    return results


def export(rows, case):
    stem = STEMS[case]
    bench.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    path = bench.ASSETS_DIR / (stem + ".mp4")
    poster = path.with_suffix(".png")
    if case == "reference":
        first, second = rows["spectrum"], rows["balanced"]
        left = f"Spectrum     /     {first['sampling_s']:.1f} s"
        right = f"Accelerator · Balanced     /     {second['sampling_s']:.1f} s"
        a, _, _ = media.load_video_and_audio(first["media_path"])
        b, _, _ = media.load_video_and_audio(second["media_path"])
        media.make_video_comparison_sheet(a, b, str(poster), title="MiniMax H3 Ref2VA, 20 steps",
                                          left_label=left, right_label=right)
        media.make_side_by_side_video(
            a, b, str(path), left, right, audio_source_path=second["media_path"],
            baseline_audio_path=first["media_path"], audio_labels=("Accelerator · Balanced", "Spectrum"),
        )
    else:
        order = MODES[case]
        media.make_four_way_comparison(
            rows, path, bench.TEXT_FRAMES, (bench.TEXT_W, bench.TEXT_H),
            order=order, labels=[LABELS[k] for k in order], poster_path=poster,
        )
    print(f"Saved {stem}, {path.stat().st_size/1e6:.2f} MB")


def measure(rows, case, *, comparator="spectrum"):
    """Keep the text-only stock scores separate from the Spectrum comparisons."""
    reference = media.load_video_and_audio(rows[comparator]["media_path"])
    comparisons = {}
    for mode, row in rows.items():
        if mode == comparator:
            continue
        scores = media.video_metrics(reference, media.load_video_and_audio(row["media_path"]))
        ratio = row["sampling_s"] / rows[comparator]["sampling_s"]
        comparisons[mode] = {"sampling_change_pct": round(100 * (ratio - 1), 2), **scores}
    suffix = "_vs_stock" if comparator == "baseline" else ""
    path = bench.OUT_DIR / f"metrics_spectrum_{case}_accelerator{suffix}.json"
    path.write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    print(f"Saved metrics relative to {LABELS[comparator]} in {path}")
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=MODES)
    parser.add_argument("--server", default="127.0.0.1:8899")
    args = parser.parse_args()
    bench.wait_server(args.server)
    rows = render(args.server, args.case)
    export(rows, args.case)
    if args.case == "text":
        measure(rows, args.case, comparator="baseline")
    measure({k: v for k, v in rows.items() if k != "baseline"}, args.case)


if __name__ == "__main__":
    main()
