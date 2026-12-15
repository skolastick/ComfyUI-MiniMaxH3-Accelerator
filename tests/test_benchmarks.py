"""CPU checks for the public benchmark graphs and comparison files."""
import asyncio
import html
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import av
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import eval_media as media
import run_benchmarks as bench
import run_spectrum as spectrum


def audio_fixture(path, frequency):
    t = np.arange(32000) / 32000
    channels = [0.125 * np.sin(2 * np.pi * f * t) for f in (frequency, frequency / 2)]
    with av.open(str(path), "w") as mux:
        stream = mux.add_stream("aac", rate=32000, layout="stereo")
        frame = av.AudioFrame.from_ndarray(np.array(channels, dtype=np.float32), format="fltp", layout="stereo")
        frame.sample_rate = 32000
        frame.pts = 0
        mux.mux(stream.encode(frame))
        mux.mux(stream.encode())


def packets(path, track=0):
    with av.open(str(path)) as mux:
        return [(p.pts, p.dts, p.duration, bytes(p)) for p in mux.demux(mux.streams.audio[track])
                if p.dts is not None]


class BenchmarkTests(unittest.TestCase):
    def test_example_workflows_connect_the_cache_and_keep_both_decoders(self):
        examples = bench.REPO_ROOT / "example_workflows"
        settings = (bench.REPO_ROOT / "benchmarks" / "README.md").read_text(encoding="utf-8")
        prompts = [html.unescape(line[2:]) for line in settings.splitlines() if line.startswith("> ")]
        self.assertEqual(len(prompts), len(bench.COMPARISONS))
        readme = (bench.REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual([html.unescape(line[2:]) for line in readme.splitlines() if line.startswith("> ")], prompts)
        self.assertEqual({f.stem for f in examples.glob("*.json")}, set(bench.COMPARISONS))
        for case, prompt in zip(bench.COMPARISONS, prompts):
            with self.subTest(case=case):
                path = examples / f"{case}.json"
                measured, _, _ = bench.build_comparison(case, "balanced")
                conditioning = measured["cond"]["class_type"]
                graph = json.loads(path.read_text(encoding="utf-8"))
                nodes = {n["id"]: n for n in graph["nodes"]}
                self.assertEqual(len(nodes), len(graph["nodes"]))
                inputs = {}
                for link, origin, output, target, slot, kind in graph["links"]:
                    source = nodes[origin]["outputs"][output]
                    dest = nodes[target]["inputs"][slot]
                    self.assertIn(link, source["links"])
                    self.assertEqual((link, kind, kind), (dest["link"], dest["type"], source["type"]))
                    inputs[nodes[target]["type"], dest["name"]] = nodes[origin]["type"]
                widgets = {n["type"]: n.get("widgets_values", []) for n in nodes.values()}
                self.assertEqual(widgets[bench.CACHE_NODE_ID], ["Balanced"])
                self.assertEqual(widgets[conditioning][0], prompt)
                self.assertEqual(widgets["RandomNoise"], [424242, "fixed"])
                upstream = {"drummer": "LoraLoaderModelOnly", "kayak": "MiniMaxH3ContextWindows"}
                self.assertEqual(inputs[bench.CACHE_NODE_ID, "model"], upstream.get(case, "UNETLoader"))
                for downstream in ("BasicScheduler", "BasicGuider"):
                    self.assertEqual(inputs[downstream, "model"], bench.CACHE_NODE_ID)
                if conditioning == "MiniMaxH3ImageConditioning":
                    self.assertEqual(inputs["SaveImage", "images"], "VAEDecode")
                else:
                    self.assertEqual(inputs["CreateVideo", "images"], "VAEDecode")
                    self.assertEqual(inputs["CreateVideo", "audio"], "VAEDecodeAudio")
                    self.assertEqual(inputs["SaveVideo", "video"], "CreateVideo")

    def test_published_runs_warm_up_once_and_keep_the_same_inputs(self):
        for case in bench.COMPARISONS:
            with self.subTest(case=case):
                reference = None
                for mode in bench.COMPARISON_MODES:
                    graph, sampler, _ = bench.build_comparison(case, mode)
                    seed, = [n["inputs"]["noise_seed"] for n in graph.values() if n["class_type"] == "RandomNoise"]
                    self.assertEqual(seed, 424243 if mode == "warm" else 424242)
                    cache = [n["inputs"]["preset"] for n in graph.values() if n["class_type"] == bench.CACHE_NODE_ID]
                    names = {"balanced": "Balanced", "max_speed": "Max Speed"}
                    self.assertEqual(cache, [names[mode]] if mode in names else [])
                    self.assertEqual("first_step" in graph, mode == "warm")
                    if mode == "warm":
                        self.assertEqual(graph[sampler]["inputs"]["sigmas"], ["first_step", 0])
                    condition = graph["cond"]["inputs"]
                    self.assertTrue(condition["prompt"].strip())
                    if reference is None:
                        reference = condition
                    self.assertEqual(condition, reference)

    def test_all_runs_only_the_six_current_comparisons(self):
        cases = ("robot", "zebra", "train", "drummer", "kayak", "coast")
        self.assertEqual(bench.COMPARISONS, cases)
        with tempfile.TemporaryDirectory() as work, patch.object(bench, "OUT_DIR", Path(work)), \
                patch.object(bench, "run_prompt", return_value={"sampling_s": 1.0}) as run, patch("builtins.print"):
            bench.run_suite("unused", "all", "res_multistep")
            self.assertEqual(run.call_count, len(cases) * 4)
            for case in cases:
                rows = json.loads((Path(work) / f"comparison_{case}.json").read_text(encoding="utf-8"))
                self.assertEqual(list(rows), ["stock", "balanced", "max_speed"])

    @patch("builtins.print")
    @patch.object(bench.urllib.request, "urlopen")
    def test_server_lookup_matches_workflow_id(self, urlopen, _print):
        urlopen.return_value.__enter__.return_value.read.return_value = (
            b'{"MiniMaxH3Accelerator":{"display_name":"MiniMax H3 Accelerator"}}'
        )
        self.assertEqual(bench.wait_server("unused", timeout=1)["display_name"], "MiniMax H3 Accelerator")
        urlopen.assert_called_once_with("http://unused/object_info/MiniMaxH3Accelerator", timeout=3)

    @patch.object(bench.aiohttp, "ClientSession")
    def test_preflight_failure_prevents_prompt_submission(self, client):
        session = MagicMock()
        client.return_value.__aenter__.return_value = session
        with tempfile.TemporaryDirectory() as work, patch.object(bench, "OUT_DIR", Path(work)):
            (Path(work) / "require_submission_check").touch()
            with patch.object(bench, "before_submit", None), self.assertRaisesRegex(RuntimeError, "preflight"):
                asyncio.run(bench._run_prompt_async("unused", {}, "test", "save"))
            check = AsyncMock(side_effect=RuntimeError("No current readings"))
            with patch.object(bench, "before_submit", check):
                for tag in ("warm", "baseline", "balanced", "max_speed"):
                    with self.assertRaisesRegex(RuntimeError, "No current readings"):
                        asyncio.run(bench._run_prompt_async("unused", {}, tag, "save"))
                    check.assert_awaited_with(session, "http://unused/prompt", {}, tag)
            session.post.assert_not_called()

    @patch("builtins.print")
    @patch.object(media, "make_ref2va_grid")
    @patch.object(bench, "eval_video_run", return_value={})
    @patch.object(bench, "run_prompt")
    def test_reference_groups_get_fresh_baselines_and_distinct_exports(self, run, evaluate, grid, _print):
        stems = set()
        for turbo in (False, True):
            for long_ref in (False, True):
                run.reset_mock()
                evaluate.reset_mock()
                run.side_effect = [{"sampling_s": sec, "total_s": sec + 5} for sec in (35, 40, 30, 25)]
                key, rows = bench.run_reference_case("unused", turbo=turbo, long_ref=long_ref, sampler="res_multistep")
                self.assertEqual(len(run.call_args_list), 4)
                self.assertEqual(list(rows), ["baseline", "balanced", "max_speed"])
                reference = bench.STOCK_VIDEO_90 if long_ref else bench.STOCK_VIDEO
                for i, call in enumerate(run.call_args_list):
                    _, graph, sample, _ = call.args
                    tag = sample.removeprefix("sampler_")
                    self.assertEqual(graph["vid"]["inputs"]["file"], reference)
                    portrait = bench.STOCK_RED_CURLS if long_ref else bench.STOCK_REF_IMG
                    self.assertEqual(graph["img"]["inputs"]["image"], portrait)
                    self.assertEqual(graph["cond"]["inputs"]["prompt"],
                                     bench.REF2VA_LONG_PROMPT if long_ref else bench.REF2VA_PROMPT)
                    self.assertEqual(graph["noise_" + tag]["inputs"]["noise_seed"], 424243 if i == 0 else 424242)
                    self.assertEqual(graph["sched_" + tag]["inputs"]["steps"], 8 if turbo else 20)
                    self.assertEqual("lora" in graph, turbo)
                    quick = long_ref and i == 0
                    self.assertEqual("first_step" in graph, quick)
                    if quick:
                        self.assertEqual(graph[sample]["inputs"]["sigmas"], ["first_step", 0])
                        self.assertEqual(graph["first_step"]["inputs"], {"sigmas": ["sched_" + tag, 0], "step": 1})
                    cached = i != 1 and not quick
                    self.assertEqual("cache_" + tag in graph, cached)
                    if cached:
                        self.assertEqual(graph["cache_" + tag]["inputs"]["preset"],
                                         "Max Speed" if i == 3 else "Balanced")
                self.assertEqual(rows["baseline"]["sampling_s"], 40)
                self.assertEqual(len(evaluate.call_args_list), 2)
                for call in evaluate.call_args_list:
                    base, cached, png, movie, _, preset = call.args
                    self.assertIs(base, rows["baseline"])
                    self.assertEqual(cached["sampling_speedup"], round(40 / cached["sampling_s"], 2))
                    self.assertEqual(cached["total_speedup"], round(45 / cached["total_s"], 2))
                    self.assertEqual(movie.stem, png.stem)
                    self.assertTrue(movie.stem.endswith(f"{key}_{preset}"))
                    self.assertNotIn(movie.stem, stems)
                    stems.add(movie.stem)
                self.assertEqual(grid.call_args.args[1], bench.COMFY_INPUT / reference)
                self.assertEqual(grid.call_args.args[2], bench.COMFY_INPUT / portrait)
                self.assertTrue(grid.call_args.args[3].stem.endswith(f"{key}_grid"))
                poster = grid.call_args.kwargs["poster_path"]
                self.assertEqual(poster, grid.call_args.args[3].with_suffix(".png") if long_ref and not turbo else None)

    @patch.object(bench, "ensure_stock_scene_image")
    def test_graph_pairs(self, _scene):
        for builder, kwargs, frames in [
            (bench.build_ref2va_prompt, {}, 90),
            (bench.build_ref2va_prompt, {"reference_video": bench.STOCK_VIDEO_90}, 90),
            (bench.build_ref2va_prompt, {"steps": 8, "lora_name": bench.TURBO_REF2VA_LORA}, 90),
            (bench.build_fl2va_prompt, {}, 90),
            (bench.build_fl2va_prompt, {"steps": 8, "sampler": "euler", "turbo": True}, 90),
            (bench.build_text_prompt, {}, 141),
            (bench.build_fl2va_prompt, {"length": bench.CONTINUOUS_FRAMES, "use_context_windows": True}, 107),
            (bench.build_ref2va_prompt, {"width": 864, "height": 480, "length": 22, "steps": 8}, 22),
            (bench.build_h3_image_prompt, {}, None),
            (bench.build_h3_image_prompt, {"width": 2048, "height": 2048}, None),
            (bench.build_h3_image_prompt, {"width": 4096, "height": 4096, "image_case": "image_coast"}, None),
        ]:
            base, _, _ = builder("test", **kwargs)
            self.assertEqual(base["cond"]["inputs"].get("length"), frames)
            if builder is bench.build_ref2va_prompt:
                self.assertEqual(base["vid"]["inputs"]["file"], kwargs.get("reference_video", bench.STOCK_VIDEO))
            first = base["cond"]["inputs"]
            if builder is bench.build_fl2va_prompt:
                self.assertEqual((first["width"], first["height"]), (896, 1120))
                self.assertEqual(first["width"] * 5, first["height"] * 4)
                if kwargs.get("turbo"):
                    self.assertEqual(first["first_frame"], ["fit", 0])
                    self.assertEqual(first["prompt"], bench.TURBO_I2V_PROMPT)
                    self.assertEqual(base["fit"]["inputs"]["crop"], "center")
                    self.assertEqual(base["img"]["inputs"]["image"], bench.STOCK_CYCLIST)
                    self.assertEqual(base["lora"]["inputs"], {"model": ["unet", 0],
                                     "lora_name": bench.TURBO_FL2VA_LORA, "strength_model": 1.0})
                    self.assertEqual(base["guider_test"]["inputs"]["model"], ["lora", 0])
            if builder is bench.build_text_prompt:
                self.assertEqual((first["width"], first["height"]), (928, 512))
                self.assertEqual(frames % 17, 5)
                self.assertLess(abs(frames / 24 - 6), 0.15)
                self.assertEqual(first["prompt"], bench.TEXT_PROMPT)
                self.assertFalse({"first_frame", "last_frame"} & set(first))
                self.assertEqual(base["unet"]["inputs"]["unet_name"], bench.FL2VA_MODEL)
                self.assertFalse(any(n["class_type"] in {"LoadImage", "LoadVideo", "MiniMaxH3AddGuide"}
                                     for n in base.values()))
            if "cw" in base:
                window = base["cw"]["inputs"]
                self.assertEqual([window[k] for k in ("context_length", "context_overlap",
                                                      "carry_frames", "sequential_steps")], [56, 22, 22, 10])
            # Removing the cache must recover the exact same graph, including seed and model patches.
            for preset in ("balanced", "max_speed"):
                with self.subTest(preset=preset, builder=builder.__name__, kwargs=kwargs):
                    cached, _, _ = builder("test", preset=preset, **kwargs)
                    node = cached.pop("cache_test")
                    self.assertEqual(node["class_type"], "MiniMaxH3Accelerator")
                    self.assertEqual(set(node["inputs"]), {"model", "preset"})
                    self.assertEqual(node["inputs"]["preset"], bench.PRESET_LABELS[preset])
                    for key in ("guider_test", "sched_test"):
                        self.assertEqual(cached[key]["inputs"]["model"], ["cache_test", 0])
                        cached[key]["inputs"]["model"] = node["inputs"]["model"]
                    self.assertEqual(base, cached)

    @patch("builtins.print")
    @patch.object(bench, "ensure_stock_scene_image")
    @patch.object(bench, "eval_image_run", return_value={})
    @patch.object(bench, "eval_video_run", return_value={})
    @patch.object(media, "make_three_way_comparison")
    @patch.object(bench, "run_prompt")
    def test_turbo_and_image_schedules(self, run, triple, video, image, _scene, _print):
        with tempfile.TemporaryDirectory() as work, patch.object(bench, "OUT_DIR", Path(work)):
            for case, prefix, steps in [("turbo_i2v", "b3_i2v", 8), ("image", "b4_4mp", 6),
                                        ("image_coast", "b4_coast_16mp", 6)]:
                run.reset_mock()
                run.side_effect = [{"sampling_s": sec, "total_s": sec + 5} for sec in (35, 40, 30, 25)]
                bench.run_suite("unused", case, "res_multistep")
                self.assertEqual(run.call_count, 4)
                for call, suffix in zip(run.call_args_list, ("warm", "baseline", "balanced", "max_speed")):
                    _, graph, sample, _ = call.args
                    tag = f"{prefix}_{suffix}"
                    self.assertEqual(sample, "sampler_" + tag)
                    self.assertEqual(graph["noise_" + tag]["inputs"]["noise_seed"], 424243 if suffix == "warm" else 424242)
                    self.assertEqual(graph["sched_" + tag]["inputs"]["steps"], steps)
                    self.assertEqual(graph["ks_" + tag]["inputs"]["sampler_name"], "euler")
                    cond = graph["cond"]["inputs"]
                    side = 4096 if case == "image_coast" else 2048
                    self.assertEqual((cond["width"], cond["height"]), (896, 1120) if steps == 8 else (side, side))
                    if case in bench.IMAGE_CASES:
                        files = bench.COAST_REFERENCES if case == "image_coast" else (bench.STOCK_SCENE_IMG, bench.STOCK_REF_IMG)
                        expected = bench.IMAGE_COAST_PROMPT if case == "image_coast" else bench.IMAGE_EDIT_PROMPT
                        self.assertEqual(cond["prompt"], expected)
                        self.assertEqual(sum(v["class_type"] == "LoadImage" for v in graph.values()), len(files))
                        self.assertEqual(sum(k.startswith("images.") for k in cond), len(files))
                        for i, filename in enumerate(files):
                            source, channel = cond[f"images.image_{i}"]
                            self.assertEqual(channel, 0)
                            self.assertEqual(graph[source]["inputs"]["image"], filename)
                    if suffix == "warm":
                        self.assertEqual(graph["first_step"], {
                            "class_type": "SplitSigmas", "inputs": {"sigmas": ["sched_" + tag, 0], "step": 1},
                        })
                        self.assertEqual(graph[sample]["inputs"]["sigmas"], ["first_step", 0])
                        decode_node = "vdec_" if steps == 8 else "idec_"
                        self.assertEqual(graph[decode_node + tag]["inputs"]["samples"], [sample, 1])
                    else:
                        self.assertNotIn("first_step", graph)
                        self.assertEqual(graph[sample]["inputs"]["sigmas"], ["sched_" + tag, 0])
                    if suffix in ("warm", "baseline"):
                        self.assertNotIn("cache_" + tag, graph)
                    else:
                        self.assertEqual(graph["cache_" + tag]["inputs"]["preset"], bench.PRESET_LABELS[suffix])
            self.assertEqual(triple.call_count, 1)
            self.assertEqual(triple.call_args.kwargs["steps"], 8)
            self.assertEqual(image.call_count, 4)
            self.assertEqual([c.kwargs["detail_origin"] for c in image.call_args_list],
                             [(1/4, 1/16)] * 2 + [(1/8, 7/16)] * 2)
            self.assertEqual(video.call_count, 2)

    def test_spectrum_changes_only_cache_connections_and_presets(self):
        for case in ("text", "reference"):
            for mode in spectrum.MODES[case]:
                tag = f"b6_{case}_{mode}"
                with self.subTest(case=case, mode=mode):
                    graph, sampler, save = spectrum.build_prompt(case, mode)
                    self.assertEqual(graph[sampler]["class_type"], "SamplerCustomAdvanced")
                    self.assertEqual(graph[save]["class_type"], "SaveVideo")
                    self.assertEqual(graph[f"noise_{tag}"]["inputs"]["noise_seed"], 424242)
                    self.assertEqual(graph[f"sched_{tag}"]["inputs"]["steps"], 20)
                    model = graph[f"guider_{tag}"]["inputs"]["model"]
                    self.assertEqual(graph[f"sched_{tag}"]["inputs"]["model"], model)
                    if mode == "spectrum":
                        self.assertEqual(model, ["spectrum", 0])
                        patch = graph.pop("spectrum")
                        self.assertEqual(patch["class_type"], "SpectrumApplyMiniMaxH3")
                        model = patch["inputs"].pop("model")
                        self.assertEqual(patch["inputs"], {**spectrum.SPECTRUM_DEFAULTS, "debug": True})
                        self.assertTrue(patch["inputs"]["offline_smoothing_replay"])
                    if mode not in ("baseline", "spectrum"):
                        self.assertEqual(model, [f"cache_{tag}", 0])
                        cache = graph.pop(model[0])
                        self.assertEqual(cache["class_type"], "MiniMaxH3Accelerator")
                        self.assertEqual(cache["inputs"]["preset"], bench.PRESET_LABELS[mode])
                        model = cache["inputs"]["model"]
                    self.assertEqual(model, ["unet", 0])
                    for name in ("sched", "guider"):
                        graph[f"{name}_{tag}"]["inputs"]["model"] = model
                    if case == "text":
                        original, _, _ = bench.build_text_prompt(tag)
                        self.assertNotEqual(original["cond"]["inputs"]["prompt"], spectrum.SPECTRUM_PROMPT)
                        original["cond"]["inputs"]["prompt"] = spectrum.SPECTRUM_PROMPT
                    else:
                        original, _, _ = bench.build_ref2va_prompt(tag, reference_video=bench.STOCK_VIDEO_90)
                    self.assertEqual(graph, original)
        for case in ("text", "reference"):
            with self.assertRaises(ValueError):
                spectrum.build_prompt(case, "stacked")

    def test_night_market_renders_one_warmup_and_four_distinct_methods(self):
        def fake_render(server, graph, sampler, save):
            return {"sampling_s": 1.0, "name": sampler}

        with tempfile.TemporaryDirectory() as work, patch.object(bench, "OUT_DIR", Path(work)), \
                patch.object(spectrum, "check_spectrum"), patch("builtins.print"), \
                patch.object(bench, "run_prompt", side_effect=fake_render) as run:
            rows = spectrum.render("test", "text")
            expected = ["baseline", "spectrum", "balanced", "max_speed"]
            self.assertEqual(list(rows), expected)
            self.assertEqual([call.args[2] for call in run.call_args_list],
                             ["sampler_b6_text_" + key for key in ["warm", *expected]])
            self.assertEqual(json.loads((Path(work) / "results_spectrum_text_accelerator.json").read_bytes()), rows)

    def test_spectrum_preload_runs_one_interval_without_either_cache(self):
        for case in ("text", "reference"):
            graph, sampler, _ = spectrum.build_prompt(case, "warm")
            self.assertEqual(graph[sampler]["inputs"]["sigmas"], ["first_step", 0])
            self.assertEqual(graph["first_step"]["inputs"]["step"], 1)
            self.assertFalse(any(n["class_type"] in (bench.CACHE_NODE_ID, spectrum.SPECTRUM_ID)
                                 for n in graph.values()))

    def test_portrait_detail_uses_the_same_upper_crop_on_both_sides(self):
        y, x = np.indices((384, 384))
        left = np.stack((x, y, x ^ y), axis=-1).astype(np.uint8)
        right = 255 - left
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "detail.png"
            media.make_image_comparison_sheet(left, right, path, "Test", max_col_width=192,
                                              detail_origin=bench.IMAGE_DETAILS["image"])
            sheet = media.load_image(str(path))
            for col, original in enumerate((left, right)):
                offset = 8 + 200 * col
                np.testing.assert_array_equal(sheet[284:476, offset:offset + 192], original[24:216, 96:288])

    def test_comparison_preserves_both_stereo_tracks(self):
        with tempfile.TemporaryDirectory() as work:
            cached, baseline, pair = [Path(work) / x for x in ("cached.m4a", "base.m4a", "pair.mp4")]
            audio_fixture(cached, 330)
            audio_fixture(baseline, 440)
            frames = np.zeros((24, 64, 128, 3), dtype=np.uint8)
            media.make_side_by_side_video(frames, frames, str(pair), "Baseline", "Cached",
                                          audio_source_path=str(cached), baseline_audio_path=str(baseline))
            media.check_reference(pair, 24)
            with self.assertRaisesRegex(ValueError, "Expected 90 frames"):
                media.check_reference(pair, 90)
            self.assertEqual(packets(cached), packets(pair, 0))
            self.assertEqual(packets(baseline), packets(pair, 1))
            with av.open(str(pair)) as mux:
                streams = mux.streams.audio
                self.assertEqual([s.layout.name for s in streams], ["stereo", "stereo"])
                self.assertEqual([s.metadata["handler_name"] for s in streams], ["With Node", "Without Node"])
                self.assertTrue(streams[0].disposition & av.stream.Disposition.default)
                self.assertFalse(streams[1].disposition & av.stream.Disposition.default)
            video, audio, rate = media.load_video_and_audio(str(pair))
            self.assertEqual((len(video), audio.shape, rate), (24, (2, 32000), 32000))
            self.assertGreater(np.std(audio[0] - audio[1]), 0.01)
            self.assertEqual(media.compute_audio_metrics(audio, audio)["stft_mag_cosine"], 1.0)

    def test_spectrum_metrics_compare_each_render_with_spectrum_alone(self):
        frames = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        altered = frames.copy()
        altered[0] += 10
        altered[1] += 40
        sound = np.random.default_rng(42).standard_normal((2, 3200)).astype(np.float32)
        original = (frames, sound, 32000)
        changed = (altered, -sound, 32000)
        clips = {"balanced": changed, "spectrum": original, "max_speed": original}
        durations = {"balanced": 120, "spectrum": 100, "max_speed": 70}
        rows = {k: {"media_path": k, "sampling_s": v} for k, v in durations.items()}
        with tempfile.TemporaryDirectory() as work, patch.object(bench, "OUT_DIR", Path(work)), \
                patch.object(media, "load_video_and_audio", side_effect=clips.__getitem__), patch("builtins.print"):
            scores = spectrum.measure(rows, "text")
            saved = json.loads((Path(work) / "metrics_spectrum_text_accelerator.json").read_text(encoding="utf-8"))
            self.assertEqual(scores, saved)
            rows["baseline"] = {"media_path": "spectrum", "sampling_s": 150}
            stock = spectrum.measure(rows, "text", comparator="baseline")
            self.assertEqual(set(stock), {"spectrum", "balanced", "max_speed"})
            self.assertEqual(stock["balanced"]["sampling_change_pct"], -20.0)
            self.assertEqual(stock["spectrum"]["sampling_change_pct"], -33.33)
            self.assertEqual(json.loads((Path(work) / "metrics_spectrum_text_accelerator_vs_stock.json").read_bytes()), stock)
            self.assertEqual(json.loads((Path(work) / "metrics_spectrum_text_accelerator.json").read_bytes()), saved)
        self.assertEqual(set(scores), {"balanced", "max_speed"})
        self.assertEqual(scores["balanced"]["sampling_change_pct"], 20.0)
        self.assertEqual(scores["max_speed"]["sampling_change_pct"], -30.0)
        self.assertEqual(scores["balanced"]["audio"]["waveform_cosine"], -1.0)
        self.assertEqual(scores["max_speed"]["ssim"], 1.0)
        self.assertAlmostEqual(scores["balanced"]["psnr_mean"], 20 * np.log10(255 / 20), places=2)
        with self.assertRaisesRegex(ValueError, "stereo audio"):
            media.video_metrics(original, (altered, None, None))
        with self.assertRaisesRegex(ValueError, "video shapes"):
            media.video_metrics(original, (altered[:1], sound, 32000))

    def test_audio_cosines_match_double_precision_reference(self):
        rng = np.random.default_rng(42)
        t = np.arange(142400) / 32000
        x = np.stack([np.sin(2 * np.pi * freq * t) for freq in (160, 240)])
        a = (x + 0.002 * rng.normal(size=x.shape)).astype(np.float32)
        b = (np.roll(x, 8, axis=1) + 0.01 * rng.normal(size=x.shape)).astype(np.float32)

        def magnitude(stereo):
            mono = np.pad(stereo.mean(axis=0, dtype=np.float64), 512, mode="reflect")
            windows = np.lib.stride_tricks.sliding_window_view(mono, 1024)[::256]
            return np.abs(np.fft.rfft(windows * np.hanning(1025)[:-1]))

        def cosine(left, right):
            left, right = left.astype(np.float64), right.astype(np.float64)
            return round(float(np.sum(left * right) / (np.linalg.norm(left) * np.linalg.norm(right))), 4)

        measured = media.compute_audio_metrics(a, b)
        self.assertEqual(measured["waveform_cosine"], cosine(a, b))
        self.assertEqual(measured["stft_mag_cosine"], cosine(magnitude(a), magnitude(b)))

    def test_comparison_rejects_truncated_video(self):
        frames = np.zeros((2, 64, 128, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as work, self.assertRaises(ValueError):
            media.make_side_by_side_video(frames, frames[:1], str(Path(work) / "bad.mp4"), "A", "B")

    def test_wide_panels_preserve_the_entire_render(self):
        frame = np.full((512, 928, 3), 91, dtype=np.uint8)
        frame[0] = 50
        frame[-1] = 140
        frame[:, 0] = 200
        frame[:, -1] = 180
        padded = np.asarray(media._panel(frame, (928, 522), True))
        np.testing.assert_array_equal(padded[5:-5], frame)
        self.assertTrue(np.all(padded[:5] == (18, 20, 25)))
        self.assertTrue(np.all(padded[-5:] == (18, 20, 25)))

    def test_three_way_keeps_render_order_and_original_audio(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for size, output, centers in [
                ((928, 512), (972, 1728), [(486, 315), (486, 891), (486, 1467)]),
                ((896, 1120), (1600, 856), [(272, 476), (800, 476), (1328, 476)]),
            ]:
                with self.subTest(size=size):
                    rows = {}
                    for i, name in enumerate(("baseline", "balanced", "max_speed")):
                        movie, audio = root / f"{name}.mp4", root / f"{name}.m4a"
                        audio_fixture(audio, 330 + i * 55)
                        frames = [av.VideoFrame.from_image(Image.new("RGB", size, (50 + i * 70 + n * 12,) * 3))
                                  for n in range(2)]
                        media._write_mp4(str(movie), frames, *size, 24, 18, [(str(audio), name)])
                        rows[name] = {"media_path": str(movie), "sampling_s": 100 - 15 * i}
                    triple = root / "three.mp4"
                    media.make_three_way_comparison(rows, triple, "H3", 2, size)
                    for i, name in enumerate(("balanced", "baseline", "max_speed")):
                        self.assertEqual(packets(triple, i), packets(rows[name]["media_path"]))
                    with av.open(str(triple)) as mux:
                        self.assertEqual([s.metadata["handler_name"] for s in mux.streams.audio],
                                         ["balanced", "Without Node", "max_speed"])
                        frames = [f.to_ndarray(format="rgb24") for f in mux.decode(video=0)]
                    self.assertEqual(len(frames), 2)
                    for n, frame in enumerate(frames):
                        self.assertEqual(frame.shape[1::-1], output)
                        for i, (x, y) in enumerate(centers):
                            self.assertAlmostEqual(frame[y-5:y+5, x-5:x+5].mean(), 50 + i * 70 + n * 12, delta=8)

    def test_night_market_grid_preserves_the_four_panels_and_tracks(self):
        size = (928, 512)
        with tempfile.TemporaryDirectory() as work, patch.object(bench, "ASSETS_DIR", Path(work)), \
                patch("builtins.print"):
            root = Path(work)
            rows = {}
            order = ("baseline", "spectrum", "balanced", "max_speed")
            for i, name in enumerate(order):
                movie, audio = root / f"{name}.mp4", root / f"{name}.m4a"
                audio_fixture(audio, 330 + i * 55)
                frames = [av.VideoFrame.from_image(Image.new("RGB", size, (35 + i * 54 + n * 16,) * 3))
                          for n in range(2)]
                media._write_mp4(str(movie), frames, *size, 24, 18, [(str(audio), name)])
                rows[name] = {"media_path": str(movie), "sampling_s": 100 - 15 * i}
            with patch.object(bench, "TEXT_FRAMES", 2):
                spectrum.export(dict(reversed(list(rows.items()))), "text")
            grid = root / "bench6_spectrum_text_four_way.mp4"
            for i, key in enumerate(order):
                self.assertEqual(packets(grid, i), packets(rows[key]["media_path"]))
            with av.open(str(grid)) as mux:
                self.assertEqual([s.metadata["handler_name"] for s in mux.streams.audio],
                                 ["Stock H3 · no cache", "Spectrum", "Accelerator · Balanced", "Accelerator · Max Speed"])
                self.assertEqual([bool(s.disposition & av.stream.Disposition.default) for s in mux.streams.audio],
                                 [True, False, False, False])
                frames = [f.to_ndarray(format="rgb24") for f in mux.decode(video=0)]
            self.assertEqual(len(frames), 2)
            with Image.open(grid.with_suffix(".png")) as poster:
                self.assertEqual(poster.size, (1920, 1200))
                frames.append(np.array(poster))
            for n, frame in zip((0, 1, 1), frames):
                self.assertEqual(frame.shape, (1200, 1920, 3))
                for i, (x, y) in enumerate(((24, 72), (968, 72), (24, 664), (968, 664))):
                    patch_mean = frame[y + 2:y + 510, x + 2:x + 926].mean()
                    self.assertAlmostEqual(patch_mean, 35 + i * 54 + n * 16, delta=8)
            with self.assertRaisesRegex(ValueError, "four different"):
                media.make_four_way_comparison(rows, grid, 2, size, order=("baseline",) * 4, labels=order)

    def test_grid_loops_only_the_reference_and_preserves_three_tracks(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            portrait = root / "portrait.png"
            Image.new("RGB", (40, 50), "white").save(portrait)
            rows = {}
            for i, name in enumerate(("original", "baseline", "balanced", "max_speed")):
                # The reference has half as many frames as each render.
                arr = np.zeros((2 if not i else 4, 96, 128, 3), dtype=np.uint8)
                for n, frame in enumerate(arr):
                    frame[:] = 16 + 46 * i + n * 12
                audio = root / f"{name}.m4a"
                audio_fixture(audio, 330 + i * 55)
                movie = root / f"{name}.mp4"
                media.make_side_by_side_video(arr, arr, str(movie), "", "", str(audio))
                rows[name] = {"media_path": str(movie), "sampling_s": 100 - 15 * i}
            grid = root / "grid.mp4"
            poster = grid.with_suffix(".png")
            media.make_ref2va_grid(rows, root / "original.mp4", portrait, grid, "Ref2VA", 20, poster_path=poster)
            for i, name in enumerate(("balanced", "baseline", "max_speed")):
                self.assertEqual(packets(grid, i), packets(rows[name]["media_path"]))
            with av.open(str(grid)) as mux:
                self.assertEqual([s.metadata["handler_name"] for s in mux.streams.audio],
                                 ["balanced", "Without Node", "max_speed"])
                frames = [f.to_ndarray(format="rgb24") for f in mux.decode(video=0)]
            self.assertEqual(len(frames), 4)
            with Image.open(poster) as image:
                self.assertLess(np.abs(np.asarray(image, dtype=np.int16) - frames[2]).mean(), 4)
            for n, frame in enumerate(frames):
                for i, (x, y) in enumerate(((170, 395), (700, 395), (170, 820), (700, 820))):
                    expected = 16 + 46 * i + (n if i else n % 2) * 12
                    self.assertAlmostEqual(frame[y-5:y+5, x-5:x+5].mean(), expected, delta=8)

    def test_batched_ssim_weights_the_last_frame(self):
        base = np.full((5, 16, 16, 3), 127, dtype=np.uint8)
        cached = base.copy()
        cached[-1] = 0
        expected = sum(media.compute_ssim(x, y) for x, y in zip(base, cached)) / len(base)
        self.assertAlmostEqual(media.compute_ssim(base, cached), expected, places=6)


if __name__ == "__main__":
    unittest.main()
