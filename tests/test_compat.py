import asyncio
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import weakref
from unittest.mock import Mock, patch
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMFY = (REPO_ROOT.parent.parent if REPO_ROOT.parent.name == "custom_nodes"
                 else Path(sys.executable).resolve().parents[1] / "ComfyUI")
COMFY_ROOT = os.environ.get("COMFYUI_PATH", str(DEFAULT_COMFY))
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)
from comfy.cli_args import args as comfy_args

pkg_path = str(REPO_ROOT)
spec = importlib.util.spec_from_file_location("rfc_pkg", os.path.join(pkg_path, "__init__.py"), submodule_search_locations=[pkg_path])
mod = importlib.util.module_from_spec(spec)
sys.modules["rfc_pkg"] = mod
# ComfyUI selects a device during import, before the first test creates a tensor.
with patch.object(comfy_args, "cpu", True):
    spec.loader.exec_module(mod)
    from comfy.ldm.minimax.model import Attention, PackedLayout, rope_rotation_table
rk = sys.modules["rfc_pkg.ref_kv_cache"]


class DummyLayout:
    def __init__(self, segs, sig=(100, 1, 2, 2, 10)):
        self.segments = segs
        self.signature = sig
        self.position_ids = None


def int8_branch(blocks, rows, width):
    span = rk._RowSpan(0, rows, 0, rows * width, "ref_audio")
    return rk._InputBranch(blocks, (span,), width)


class DummyModelSampling:
    def percent_to_sigma(self, p):
        return 1.0 - p


class DummyDM:
    sigma_shift_video = 12.0


def test_fix1_sequential_context_window_invalidation():
    state = rk.RefKVCacheState(start_step=1, refresh_steps="auto")
    sigmas = [1.0, 0.85, 0.70, 0.50, 0.30, 0.15, 0.0]
    state.prepare(sigmas, types.SimpleNamespace(blocks=[None] * 4))
    # Populate a fake completed branch for window 0 (wkey=None) at sigma=0.50
    bkey = (None, (0,), (100, 1, 2, 2, 10), (0, 600))
    b = int8_branch(4, 10, 8)
    b.valid_blocks = 4
    b.last_sigma = 0.50
    state.branches[bkey] = b
    state.last_unwindowed_sigma = 0.50

    # Window 1 starts at step 0 (sigma=1.0 > 0.50) with wkey=None
    state.active_sigma = 1.0
    state.active_step_idx = 0
    img = torch.empty(800, 8)
    state._begin_blocks({"layout": None, "transformer_options": {}, "img": img})
    assert len(state.branches) == 0, f"Expected window 0 branch cleared on sigma reset, got {len(state.branches)}"
    assert b.valid_blocks == 0 and b.nbytes == 0
    print("PASS: Fix 1 (sequential context window invalidation)")


def test_carried_window_does_not_retain_mask_rows():
    state = rk.RefKVCacheState()
    model = types.SimpleNamespace(blocks=[types.SimpleNamespace(attn=None)] * 3)
    state.prepare([1., 0.5, 0.], model)
    state.active_mode = "replay"
    state.active_branch = int8_branch(3, 4, 2)
    state.active_ref_start, state.active_ref_end = 2, 6
    mask = torch.tensor([1, 0, 0, 1], dtype=torch.long)
    borrowed = weakref.ref(mask)
    rows = [(0, 2, 13), (2, 6, 7), (6, 10, mask)]
    state.active_mod_indices = rk._dynamic_segment_indices(rows, 2, 6, 10)
    assert state.active_mod_indices == [(0, 2, 0), (2, 6, 2)]
    assert rk._dynamic_segment_indices(rows, 2, 5, 10) is None

    def block(args):
        prefix, video = args["mod_segments"]
        assert prefix == (0, 2, 13)
        assert video[:2] == (2, 6) and video[2] is borrowed()
        return {"img": args["img"]}

    state.run_block(1, {"img": torch.zeros(6, 2), "mod_segments": rows}, {"original_block": block})
    del rows, mask
    assert borrowed() is None, "Ref-KV held a graph-owned row past its block"
    print("PASS: carried window releases per-token mask rows within the graph")


@contextmanager
def cpu_transfers(free=64 * rk._GIB):
    """Use CPU tensors and synchronous copies with the real buffer and replay code."""
    real_empty = torch.empty

    def unpinned(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    with patch.object(rk, "_backend_issue", return_value=None), \
         patch.object(rk, "_pause_malloc_graph", nullcontext), \
         patch.object(rk.comfy.model_management, "get_free_memory",
                      side_effect=lambda dev, torch_free_too=False: (free, free) if torch_free_too else free), \
         patch.object(torch, "empty", unpinned), \
         patch.object(torch.cuda, "Stream", Mock), patch.object(torch.cuda, "Event", Mock), \
         patch.object(torch.cuda, "stream", return_value=nullcontext()), \
         patch.object(torch.cuda, "current_stream", return_value=Mock()):
        yield


def sample_args(tokens=5, width=8, uuid=1, text=2, kind="ref_audio", ref_audio=0):
    # The tiny budget fixtures use INT8 audio. Visual rows need groups of 256.
    start = text + ref_audio
    stop = start + tokens
    segs = [(0, text, "text")]
    if ref_audio:
        segs.append((text, start, "ref_audio"))
    segs.extend([(start, stop, kind), (stop, stop+2, "audio"), (stop+2, stop+6, "video")])
    return dict(layout=DummyLayout(segs), mod_segments=segs, img=torch.randn(stop+6, width),
                transformer_options={"uuids": [uuid]})


def prepared(limit, blocks=6, branches=1, **options):
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=None) for _ in range(blocks)])
    state = rk.RefKVCacheState(ram_limit_gib=limit/rk._GIB, min_ref_tokens=1, start_step=0, **options)
    return state.prepare([1., .8, .6, .4, .2, 0.], model, expected_branches=branches)


def test_branch_budget():
    row = 5 * (8 + 4)
    full = (6 + 2) * row
    exit_bytes = 5 * 8 * 4
    minimum = 3 * row + exit_bytes
    with cpu_transfers():
        for limit, blocks in [(0, 0), (minimum-1, 0), (minimum, 1), (full-1, 3), (full, 6)]:
            state = prepared(limit)
            state._begin_blocks(sample_args())
            assert state.peak_host_bytes == state.host_bytes <= limit
            if blocks == 0:
                assert not state.branches and not state.copy_stream and state.active_mode is None
            else:
                branch = state.active_branch
                assert branch.num_blocks == blocks
                assert state.pinned_bytes == 2 * row
                assert branch.nbytes == row * blocks + (exit_bytes if blocks < 6 else 0)
                assert (branch.exit_cpu is None) == (blocks == 6)
            state.reset()
            assert state.host_bytes == 0 and not state.branches

        # A partial exit costs extra even if the caller chose the block count manually.
        state = prepared(full, end_block=5)
        state._begin_blocks(sample_args())
        assert state.active_branch.num_blocks == 3 and state.host_bytes <= full

    with cpu_transfers(free=rk._HOST_RESERVE + minimum - 1):
        state = prepared(16 * rk._GIB)
        with patch.object(state, "_ensure_streams_and_staging", side_effect=AssertionError):
            state._begin_blocks(sample_args())
        assert state.host_bytes == 0

    # Use the 90-frame token count and the largest possible row size without allocating GiBs.
    n, width = 33447, 5376
    pin = 2*n*(width + 4)
    budget = 16*rk._GIB - pin
    assert rk._fit_blocks(budget, 50, 50, n, width, 2, n * width) == 50
    per_branch = rk._fit_blocks(budget//2, 50, 50, n, width, 2, n * width)
    assert 0 < per_branch < 50
    assert 2*(per_branch*n*(width+4) + n*width*2) <= budget

    # Only the 3,104 visual rows of the 4 MP edit use reference storage.
    n = 3104
    data = n * (width // 2)
    slot = data + n * 4
    exit_bytes = n * width * 2
    assert rk._fit_blocks(rk._GIB//4 - 2*slot, 50, 50, n, width, 2, data) == 26
    assert 28*slot + exit_bytes == 267_341_312
    assert 29*slot + exit_bytes > rk._GIB//4
    assert rk._fit_blocks(rk._GIB//2 - 2*slot, 50, 50, n, width, 2, data) == 50
    print("PASS: exact fit, partial exit, pinning and available RAM")


def test_branch_fairness():
    with cpu_transfers():
        limit = (2 + 2 * 4) * 5 * 12 + 2 * 5 * 8 * 4
        state = prepared(limit, blocks=8, branches=2)
        for i in (0, 1):
            state._begin_blocks(sample_args(uuid=i))
            branch = state.active_branch
            assert branch.num_blocks == 4
            branch.valid_blocks = 4
        assert state.host_bytes == limit
        originals = list(state.branches.values())
        state.active_step_idx = 1
        for i in (0, 1, 2, 0, 1):
            state._begin_blocks(sample_args(uuid=i))
            assert state.host_bytes <= limit
            if i == 2:
                assert state.active_mode is None
            else:
                assert state.active_mode == "replay" and state.active_branch is originals[i]

        state = prepared(100000)
        for i in range(5):
            state._begin_blocks(sample_args(tokens=3+i, uuid=i))
        assert len(state.branches) == rk._MAX_BRANCHES and state.active_mode is None
        assert state.pinned_bytes == 2 * 6 * 12
        state.active_step_idx = 3
        state._begin_blocks(sample_args(uuid=5))
        assert len(state.branches) == rk._MAX_BRANCHES
        assert [k[1] for k in state.branches] == [(1,), (2,), (3,), (5,)]
        assert state.peak_host_bytes == state.host_bytes

    guider = SimpleNamespace(conds={"positive": [1], "negative": [2]}, cfg=3., model_options={})
    assert rk._branch_count(guider) == 2
    guider.cfg = 1.
    assert rk._branch_count(guider) == 1
    guider.model_options["disable_cfg1_optimization"] = True
    assert rk._branch_count(guider) == 2
    print("PASS: shared CFG limit, no recapture loop, bounded windows and slot growth")


def test_fix3_sigma_shift_override():
    st = mod.ResidualForecastState(0.45, 0.25, 0.80, 0.25, 1, 8, False, preset_mode="Balanced")
    sigmas = [1.0 - i / 10.0 for i in range(11)]
    st.prepare(sigmas, DummyModelSampling(), DummyDM(), transformer_options={"minimax_h3_sigma_shift_video": 1.0})
    assert abs(st.sigma_shift_v - 1.0) < 1e-9
    # Verify shift=1.0 gives identity base_t == sigma
    assert abs(mod._time_shift_inv(0.5, 1.0) - 0.5) < 1e-9
    assert abs(mod._time_shift_inv(0.5, 12.0) - (0.5 / (12.0 - 5.5))) < 1e-9

    # Also test runtime transformer_options shift override in forward_wrapper
    x = torch.randn(1, 4, 1, 16, 16)
    out = x + 0.1
    st.forward_wrapper(
        lambda *a, **k: out,
        x,
        torch.tensor([500.0]),
        None,
        transformer_options={"sigmas": torch.tensor([0.5]), "uuids": [1], "minimax_h3_sigma_shift_video": 1.0},
    )
    slot = next(iter(st.slots.values()))
    recorded_base_t = slot.diffs[(1,)][0][0]
    assert abs(recorded_base_t - 0.5) < 1e-6, f"Expected base_t=0.5 for shift=1.0, got {recorded_base_t}"
    print("PASS: Fix 3 (MiniMaxH3SigmaShift / p-h3-image shift=1.0)")


def test_fix4_multistage_samplers():
    # 4A: ResidualForecastState overwrites duplicate equal-sigma corrector instead of creating dt=0 pair
    st = mod.ResidualForecastState(0.0, 0.0, 1.0, 0.25, 1, 8, False, preset_mode=None)
    st.prepare([1.0, 0.8, 0.5, 0.0], DummyModelSampling(), DummyDM())
    x = torch.randn(1, 4, 1, 16, 16)
    st.forward_wrapper(lambda *a, **k: x + 0.1, x, torch.tensor([800.0]), None,
                       transformer_options={"sigmas": torch.tensor([0.8]), "uuids": [1]})
    st.forward_wrapper(lambda *a, **k: x + 0.2, x, torch.tensor([500.0]), None,
                       transformer_options={"sigmas": torch.tensor([0.5]), "uuids": [1]})
    # Corrector at same sigma=0.5
    st.forward_wrapper(lambda *a, **k: x + 0.25, x, torch.tensor([500.0]), None,
                       transformer_options={"sigmas": torch.tensor([0.5]), "uuids": [1]})
    slot = next(iter(st.slots.values()))
    hlist = slot.diffs[(1,)]
    assert len(hlist) == 2
    assert abs(hlist[1][0] - hlist[0][0]) > 1e-4, "Duplicate sigma created zero-dt history pair!"
    assert torch.allclose(hlist[1][1], torch.full_like(x, 0.25), atol=1e-5)

    # 4B: RefKVCacheState refresh_step only fires once per branch
    rstate = rk.RefKVCacheState(start_step=1, refresh_steps="4")
    rstate.prepare([1.0, 0.9, 0.8, 0.7, 0.6, 0.4, 0.2, 0.1, 0.0], types.SimpleNamespace(blocks=[None] * 4))
    b = int8_branch(4, 8, 8)
    b.valid_blocks = 4
    assert not rstate._due_refreshes(b, 3)
    assert rstate._due_refreshes(b, 4) == {4}
    b.refreshed_steps.update(rstate._due_refreshes(b, 4))
    assert not rstate._due_refreshes(b, 4)

    # A forecast can skip the scheduled refresh. Recapture once on the next evaluation.
    rstate = rk.RefKVCacheState(start_step=1, refresh_steps="auto")
    rstate.prepare([1. - i / 20 for i in range(21)], types.SimpleNamespace(blocks=[None] * 4))
    b.refreshed_steps.clear()
    assert not rstate._due_refreshes(b, 9)
    assert rstate._due_refreshes(b, 12) == {10}
    b.refreshed_steps.update(rstate._due_refreshes(b, 12))
    assert not rstate._due_refreshes(b, 12)
    assert not rstate._due_refreshes(b, 15)
    # A newly encountered branch already captures the current values.
    assert rstate._due_refreshes(None, 12) == {10}
    print("PASS: Fix 4 (multistage sampler corrector + single refresh)")


def test_fix5_funcontrol_and_spectrum_detection():
    # This models a pair of boundary hooks. It does not run Spectrum.
    rstate = rk.RefKVCacheState()
    rstate.num_blocks = 50
    to_spectrum = {
        "patches_replace": {
            "dit": {
                ("double_block", 0): lambda a, e: a,
                ("double_block", 49): lambda a, e: a,
                ("double_block", 10): rk._RefKVBlockPatch(10),
            }
        }
    }
    assert rstate._has_incompatible_block_patch(to_spectrum) is False

    # FunControl patches intermediate blocks (e.g. block 10) -> MUST trigger graceful bypass
    class MiniMaxH3FunControlBlockPatch:
        pass

    to_fun = {
        "patches_replace": {
            "dit": {
                ("double_block", 10): MiniMaxH3FunControlBlockPatch(),
            }
        }
    }
    assert rstate._has_incompatible_block_patch(to_fun) is True

    # Attach-time guard check
    class DummyBlock:
        attn = Mock()

    class DummyModel:
        def __init__(self, patches):
            self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=[DummyBlock() for _ in range(10)]))
            self.model_options = {"transformer_options": {"patches_replace": {"dit": patches}}}
        def add_wrapper_with_key(self, *a, **k): pass
        def set_model_patch_replace(self, *a, **k): pass

    assert rk.attach_ref_kv_cache(DummyModel({("double_block", 5): MiniMaxH3FunControlBlockPatch()})) is False
    assert rk.attach_ref_kv_cache(DummyModel({("double_block", 0): lambda a, e: a})) is True
    print("PASS: Fix 5 (Fun ControlNet bypass and Spectrum-style boundary hooks)")


def test_refs_only_keep_guides_span():
    segs = [
        (0, 1024, "text"),
        (1024, 2024, "ref_img"),
        (2024, 3024, "cond"),
        (3024, 3100, "audio"),
        (3100, 6000, "video"),
    ]
    layout = DummyLayout(segs)
    # An old workflow value must never bring the prompt into the cache.
    assert rk._find_ref_span(layout, "all_refs_and_text", 512) == (1024, 3024)
    assert rk._find_ref_span(layout, "all_refs", 512) == (1024, 3024)
    assert rk._find_ref_span(layout, "refs_only_keep_guides", 512) == (1024, 2024)
    layout = DummyLayout([(0, 100, "text"), (100, 200, "cond_audio"),
                          (200, 300, "ref_audio"), (300, 900, "ref_img"),
                          (900, 1100, "audio"), (1100, 3000, "video")])
    for mode in ("all_refs_and_text", "all_refs", "refs_only_keep_guides", "video_only"):
        assert rk._find_ref_span(layout, mode, 1) == (200 if mode == "refs_only_keep_guides" else 100, 900)
    print("PASS: refs_only_keep_guides span isolation")


def test_audio_forecast_precision():
    state = mod.ResidualForecastState(0.45, 0.0, 1.0, 0.25, 1, 1, False)
    state.prepare([1., .75, .5, .25, 0.], DummyModelSampling(), DummyDM(),
                  transformer_options={"minimax_h3_sigma_shift_video": 1.0})
    audio = torch.ones(1, 32, 2, 17, dtype=torch.bfloat16)
    video = torch.ones(1, 24, 2, 4, 4, dtype=torch.bfloat16)
    # Subtracting the input and rounding the residual to BF16 loses these small values.
    for step, sigma in enumerate([1., .75]):
        v = video * (1 + step / 64)
        a = audio * ((step + 1) / 1024)
        state.forward_wrapper(lambda *args, **kwargs: [video, a], [v, audio], None, None,
                              transformer_options={"sigmas": [sigma]})
    hist = state.slots[None].diffs[(0,)]
    assert hist[-1][2].dtype == torch.float32
    assert torch.equal(hist[-1][2], a.float() - audio.float())

    def unexpected_eval(*args, **kwargs):
        raise AssertionError("Expected the third step to use the forecast")

    result = state.forward_wrapper(unexpected_eval, [v, audio], None, None,
                                   transformer_options={"sigmas": [.5]})
    assert state.skipped == 1
    assert result[1].dtype == audio.dtype and result[1].shape == audio.shape
    assert torch.equal(result[1], audio * (2.25 / 1024))
    print("PASS: 32-channel audio residuals and extrapolation in FP32")


def test_cfg_skip_accounting():
    # ComfyUI may call the diffusion model once per CFG branch in the same batch.
    def exercise(preset, maximum, schedule_negative=False):
        state = mod.ResidualForecastState(.45, 0., 1., .25, 1, 1, False, preset_mode=preset)
        state.prepare([1. - i/20 for i in range(21)], DummyModelSampling(), DummyDM())
        options = {"transformer_options": {"residual_forecast_cache": state}}
        evaluated = []

        def batch(index, model_options):
            x = torch.full((1, 4, 1, 4, 4), 1.0 + index * .01)
            sigma = .77 - .02 * index
            for uid in ([1] if schedule_negative and index < 2 else [1, 2]):
                def forward(*args, **kwargs):
                    evaluated.append((index, uid))
                    return x + uid
                y = state.forward_wrapper(forward, x, None, None,
                                          transformer_options={"sigmas": [sigma], "uuids": [uid]})
                torch.testing.assert_close(y, x + uid)

        for step in range(3 + maximum):
            mod._res_calc_cond_wrapper(batch, step, options)
            expected = step-1 if 2 <= step < 2+maximum else 0
            assert state.slots[None].consec_skips == expected, (preset, step, state.slots[None].consec_skips)
        assert [i for i, uid in evaluated if uid == 1] == [0, 1, 2 + maximum]
        assert [i for i, uid in evaluated if uid == 2] == ([2, 2 + maximum] if schedule_negative else [0, 1, 2 + maximum])
        # A step with a new negative branch still requires a real model call.
        assert (state.evaluated, state.skipped) == (3 + int(schedule_negative), maximum - int(schedule_negative))

    exercise("Balanced", 2)
    exercise("Max Speed", 3)
    exercise("Balanced", 2, schedule_negative=True)
    print("PASS: consecutive skips and sample counts across separate and scheduled CFG passes")


def test_sequential_audio_handoff():
    # Step 10 is the last prediction in sigmas[:11]. Supply two earlier
    # evaluations so the next call would normally use a forecast.
    sigmas = torch.linspace(1., 0., 21)
    native = mod.comfy.context_windows.IndexListContextHandler

    def run(preset, handler, *, separate=True, joint=False, audio=True):
        state = mod.ResidualForecastState(.45, .25, .80, .25, 1, 1, False, preset_mode=preset)
        opts = {"transformer_options": {"residual_forecast_cache": state}}
        if handler is not None:
            opts["context_handler"] = handler
        model = SimpleNamespace(model_sampling=DummyModelSampling(), diffusion_model=DummyDM())
        guider = SimpleNamespace(model_options=opts, model_patcher=SimpleNamespace(model=model))
        calls = []

        def sample(*args):
            batch_opts = guider.model_options.copy()
            if separate:
                batch_opts.pop("context_handler", None)
            active = batch_opts["transformer_options"]["residual_forecast_cache"]

            def batch(step, options):
                for uid in (0, 1):
                    tr = dict(options["transformer_options"], sigmas=sigmas[step - 1:step], uuids=[uid])
                    if joint:
                        tr["context_window"] = SimpleNamespace(index_list=[0, 1])
                    x = torch.full((1, 4, 1, 2, 2), 1. + .001 * step)
                    inputs = [x, torch.zeros(1, 32, 2, 4)] if audio else x

                    def evaluate(value, **kwargs):
                        calls.append((step, uid))
                        return [x + 1, value[1] + step] if audio else x + 1

                    result = mod._res_diff_wrapper(evaluate, inputs, transformer_options=tr)
                    if audio and (step, uid) in calls:
                        assert (result[1] == step).all()

            for step in (8, 9, 10, 11):
                mod._res_calc_cond_wrapper(batch, step, batch_opts)
            assert active.evaluated + active.skipped == 4

        sample.class_obj = guider
        mod._res_outer_wrapper(sample, None, None, None, sigmas)
        assert guider.model_options is opts
        assert calls[::2] == [(step, 0) for step, _ in calls[1::2]]
        return [step for step, uid in calls if uid == 1]

    for preset in ("Balanced", "Max Speed"):
        seq = native(None, None, sequential_steps=10)
        assert run(preset, seq) == [8, 9, 10]
        assert run(preset, seq, separate=False) == [8, 9]
        assert run(preset, seq, joint=True) == [8, 9]
        assert run(preset, seq, audio=False) == [8, 9]
        assert run(preset, native(None, None, sequential_steps=0)) == [8, 9]
        assert run(preset, SimpleNamespace(sequential_steps=10)) == [8, 9]
        assert run(preset, None) == [8, 9]


def test_six_step_guard():
    for preset in ("Balanced", "Max Speed"):
        state = mod.ResidualForecastState(0.45, 0., 1., 0.25, 1, 1, False, preset_mode=preset)
        sigmas = [1. - i / 6 for i in range(7)]
        state.prepare(sigmas, DummyModelSampling(), DummyDM())
        assert not state.step_skip_active
        x = torch.zeros(1, 4, 1, 4, 4)
        for sigma in sigmas[:-1]:
            state.begin_step()
            for uid in (1, 2):
                assert state.forward_wrapper(lambda *a, **k: x, x, None, None,
                                             transformer_options={"sigmas": [sigma], "uuids": [uid]}) is x
        assert (state.evaluated, state.skipped) == (6, 0)
        state.prepare([1. - i / 7 for i in range(8)], DummyModelSampling(), DummyDM())
        assert state.step_skip_active
    print("PASS: six-step guard and reactivation on longer schedules")


def test_storage():
    b = int8_branch(3, 5, 5376)
    assert b.nbytes == 3 * 5 * (5376 + 4)
    assert b.rows_cpu[0].dtype == torch.int8
    assert b.scales_cpu[0].dtype == torch.float32
    assert len({x.data_ptr() for x in b.rows_cpu + b.scales_cpu}) == 6
    b.clear()
    assert not b.rows_cpu and not b.scales_cpu and b.nbytes == 0
    x = torch.randn(4, 5376).to(torch.bfloat16)
    x[1].zero_()
    x[2].mul_(1000)
    q, scale = rk._encode_int8(x)
    recon = rk._decode_int8(q, scale, x.dtype)
    assert torch.isfinite(recon).all() and torch.count_nonzero(recon[1]) == 0
    assert torch.equal((q.float() * scale).to(x.dtype), recon)
    assert torch.all((recon.float() - x.float()).abs().amax(-1, keepdim=True) <= 1.6*scale)
    print("PASS: INT8 rows, FP32 scales, independent storage, zero and large inputs")


def test_mixed_storage():
    width = 5376
    segs = [(0, 7, "text"), (7, 22, "ref_img"), (22, 27, "ref_audio"), (27, 44, "ref_img"),
            (44, 48, "cond"), (48, 50, "cond_audio"), (50, 56, "audio"), (56, 60, "video")]
    layout = DummyLayout(segs)
    x = torch.randn(60, width, dtype=torch.bfloat16)
    x[12].zero_()
    assert not rk._cache_spans(layout, 0, 50, width)
    for start in (7, 22):
        spans = rk._cache_spans(layout, start, 50, width)
        visual = 36 if start < 22 else 21
        n = 50 - start
        branch = rk._InputBranch(1, spans, width)
        assert branch.int4_rows == visual and branch.ref_len == n
        assert branch.nbytes == visual * 2692 + (n - visual) * 5380
        data, scales = branch.rows_cpu[0], branch.scales_cpu[0]
        rk._pack_rows(x[start:50], spans, data, scales)
        live = torch.cat((x[:start], x[50:]))
        actual = rk._rebuild_input(live, start, spans, data, scales)
        assert actual.shape == x.shape and actual.dtype == x.dtype and torch.isfinite(actual).all()
        assert torch.equal(actual[:start], x[:start]) and torch.equal(actual[50:], x[50:])
        assert not actual[12].count_nonzero()
        for span in spans:
            a, b = start + span.start, start + span.end
            packed = data[span.byte_start:span.byte_end].view(b - a, -1)
            scale = scales[span.start:span.end]
            if span.kind in ("ref_img", "cond"):
                assert span.int4 and packed.shape[1] == width // 2
                expected = rk._eager_int4(packed, scale.flatten(), convrot_groupsize=256, output_dtype=x.dtype)
            else:
                q, s = rk._encode_int8(x[a:b])
                assert not span.int4 and torch.equal(q, packed) and torch.equal(s, scale)
                expected = rk._decode_int8(q, s, x.dtype)
            torch.testing.assert_close(actual[a:b], expected)
    for wrong in ([(0, 2, "ref_audio"), (3, 5, "ref_img")], [(0, 3, "ref_audio"), (2, 5, "cond")],
                  [(0, 2, "ref_img"), (2, 5, "text")],
                  [(0, 2, "audio"), (2, 5, "ref_img")], [(0, 3, "ref_img"), (3, 5, "video")]):
        assert not rk._cache_spans(DummyLayout(wrong), 0, 5, width)
    # The eager decoder bounds temporary memory when a large GPU span fails.
    packed, scales = rk._encode_int4(torch.randn(1025, 256))
    torch.testing.assert_close(rk._decode_int4(packed, scales, torch.float32, eager=True),
                               rk._decode_int4(packed, scales, torch.float32))
    print("PASS: mixed references, live text and stereo targets, zero inputs and invalid layouts")


def test_mixed_budget():
    # The largest byte buffer and the most FP32 scales can belong to different branches.
    with cpu_transfers():
        state = prepared(1_000_000)
        for i, (audio, images, rows, size) in enumerate(((2, 14, 16, 2304), (11, 1, 16, 2944), (2, 18, 20, 2944))):
            state._begin_blocks(sample_args(images, 256, uuid=i, ref_audio=audio, kind="ref_img"))
            assert state.slot_capacity == rows and state.byte_capacity == size
            assert state.pinned_bytes == 2 * (size + rows * 4)
            assert all(slot.numel() == size for slot in state.pin_rows + state.rows_gpu)
        state.reset()
        assert state.host_bytes == state.byte_capacity == state.slot_capacity == 0

        # The same token count can represent different types of cached rows.
        state = prepared(1_000_000)
        for kind in ("ref_img", "ref_audio", "cond", "cond_audio"):
            state._begin_blocks(sample_args(width=256, kind=kind))
            assert state.active_mode == "capture"
            assert state.active_branch.int4_rows == (5 if kind in ("ref_img", "cond") else 0)
            state.active_branch.valid_blocks = state.num_blocks
        assert len(state.branches) == 4

        slot = 2 * 260 + 5 * 132
        full = 14 * slot
        minimum = 3 * slot + 7 * 256 * 4
        for limit, count in ((minimum - 1, 0), (minimum, 1), (full - 1, 5), (full, 12)):
            state = prepared(limit, blocks=12)
            state._begin_blocks(sample_args(width=256, kind="ref_img", ref_audio=2))
            assert (state.active_branch.num_blocks if state.active_branch else 0) == count
            assert state.host_bytes == state.peak_host_bytes <= limit
    print("PASS: independent byte and row capacities, mixed layouts and exact RAM limits")


def test_int4_unavailable():
    pack = sample_args(width=256, kind="ref_img", ref_audio=2)
    cap = 14 * (2 * 260 + 5 * 132)  # full INT4 cache, only three INT8 blocks with the exit
    with cpu_transfers():
        for op in ("quantize_convrot_w4a4_weight", "dequantize_convrot_w4a4_weight"):
            with patch.object(rk.comfy.quant_ops.ck, op, None):
                state = prepared(cap, blocks=12)
                state._begin_blocks(pack)
                b = state.active_branch
                assert state.int4_available is False and not state.disabled_reason
                assert state.active_mode == "capture" and not b.int4_rows and b.num_blocks == 3
                assert state.host_bytes == 5 * 7 * 260 + 7 * 256 * 4 <= cap
                b.valid_blocks = b.num_blocks
                state._begin_blocks(pack)
                assert state.active_mode == "replay" and state.active_branch is b
        with patch.object(rk, "_probe_int4", side_effect=RuntimeError("no kernel image available")) as probe:
            state = prepared(cap, blocks=12)
            state._begin_blocks(pack)
            state._begin_blocks(pack)
            assert probe.call_count == 1 and not state.active_branch.int4_rows
        with patch.object(rk, "_probe_int4", side_effect=RuntimeError("unrelated device fault")):
            try:
                prepared(cap, blocks=12)._begin_blocks(pack)
            except RuntimeError as err:
                assert str(err) == "unrelated device fault"
            else:
                raise AssertionError("an unrelated failure must not select INT8")
        with patch.object(rk, "_probe_int4", side_effect=torch.OutOfMemoryError("probe allocation")):
            state = prepared(cap, blocks=12)
            state._begin_blocks(pack)
            assert state.disabled_reason and not state.host_bytes and state.active_mode is None
        state = prepared(cap, blocks=12)
        state._begin_blocks(sample_args(width=8, kind="cond"))
        assert not state.active_branch.int4_rows
    print("PASS: automatic INT8 fallback replans storage and preserves the user's RAM limit")


def test_late_int4_rejection():
    pack = sample_args(width=256, kind="cond", ref_audio=2)
    x = pack["img"]
    cap = 14 * (2 * 260 + 5 * 132)
    with cpu_transfers():
        state = prepared(cap, blocks=12)
        state._begin_blocks(pack)
        first = state.active_branch
        assert first.int4_rows == 5 and first.num_blocks == 12
        native = Mock(return_value=x)
        state._make_capture_attention(0, native)(x)
        with patch.object(rk, "_encode_int4", side_effect=NotImplementedError("shape")):
            assert state._make_capture_attention(1, native)(x) is x
        assert native.call_count == 2 and state.captured_steps == 0
        assert state.active_mode is None and not state.host_bytes and not first.nbytes
        assert not state.disabled_reason and state.int4_available is False
        state._begin_blocks(pack)
        assert state.active_mode == "capture" and not state.active_branch.int4_rows
        assert state.active_branch.num_blocks == 3 and state.host_bytes <= cap

        # A decoder can fail after reference rows have left the live stream.
        # Finish that replay with the same packed data, then switch to INT8.
        state = prepared(cap, blocks=12)
        state._begin_blocks(pack)
        b = state.active_branch
        attn = Attention(256, 2, 128, 1e-6, operations=torch.nn).requires_grad_(False)
        freq = rope_rotation_table(torch.randn(len(x), 48).repeat(1, 2), x.dtype)
        for i in range(b.num_blocks):
            state._make_capture_attention(i, native)(x)
        for slot in range(rk._SLOTS):
            state._flush_capture_slot(slot)
        assert b.valid_blocks == b.num_blocks
        state._begin_blocks(pack)
        assert state.active_mode == "replay"
        replay = state._make_replay_attention(0, attn)
        live = torch.cat((x[:state.active_ref_start], x[state.active_ref_end:]))
        expected = replay(live, rope_freqs=freq)
        with patch.object(rk.comfy.quant_ops.ck, "dequantize_convrot_w4a4_weight",
                          side_effect=NotImplementedError("rejected shape")) as reject:
            for i in (0, 1):
                fn = state._make_replay_attention(i, attn)
                torch.testing.assert_close(fn(live, rope_freqs=freq), expected)
        assert reject.call_count == 1 and state.use_torch_decode and not state.int4_available
        state._begin_blocks(pack)
        assert not b.nbytes and not state.use_torch_decode
        assert state.active_mode == "capture" and not state.active_branch.int4_rows
        assert state.active_branch.num_blocks == 3 and state.host_bytes <= cap
        state.reset()
        assert state.int4_available is None and state.host_bytes == 0
    print("PASS: capture and replay recover from a late INT4 kernel rejection within budget")


def test_visual_roundtrip():
    # A full and a partial replay must agree with attention on independently
    # reconstructed reference rows, including a live prefix and stereo targets.
    width = 256
    segments = [(0, 2, "text"), (2, 7, "ref_img"), (7, 11, "ref_audio"),
                (11, 16, "cond"), (16, 20, "audio"), (20, 28, "video")]
    args = dict(layout=DummyLayout(segments), mod_segments=segments, img=torch.randn(28, width),
                transformer_options={"uuids": [5]})
    targets = torch.tensor([0, 1, *range(16, 28)])
    rope = rope_rotation_table(torch.randn(28, 48).repeat(1, 2), torch.float32)

    class Stack:
        def __init__(self):
            self.class_obj = SimpleNamespace(blocks=[
                SimpleNamespace(attn=Attention(width, 2, 128, 1e-6, operations=torch.nn).requires_grad_(False))
                for _ in range(4)
            ])

        def __call__(self, x, transformer_options):
            self.inputs = []
            for i, block in enumerate(self.class_obj.blocks):
                self.inputs.append(x)

                def original(call):
                    fn = call.get("attention", block.attn)
                    return {"img": call["img"] + fn(call["img"], rope_freqs=rope)}

                x = state.run_block(i, dict(args, img=x), {"original_block": original})["img"]
            return x

    stack = Stack()
    for stop in (2, 4):
        state = prepared(100_000, blocks=4, end_block=stop, refresh_steps="2")
        with cpu_transfers():
            def run(x, sigma):
                opts = args["transformer_options"]
                opts["sigmas"] = [sigma]
                return state.forward_wrapper(stack, x, transformer_options=opts)

            run(args["img"], 1.)
            captured = stack.inputs
            branch = next(iter(state.branches.values()))
            assert branch.int4_rows == 10 and branch.ref_len == 14 and branch.valid_blocks == stop
            current = torch.randn_like(args["img"])
            actual = run(current, .8)
            assert state.replayed_steps == 1
            expected = current.clone()
            for i, block in enumerate(stack.class_obj.blocks):
                if i < stop:
                    for a, b in ((2, 7), (11, 16)):
                        q, s = rk.comfy.quant_ops.ck.quantize_convrot_w4a4_weight(captured[i][a:b])
                        expected[a:b] = rk._eager_int4(q, s, output_dtype=expected.dtype)
                    q, s = rk._encode_int8(captured[i][7:11])
                    expected[7:11] = q.float() * s
                elif i == stop:
                    expected[2:16] = captured[stop][2:16]
                expected = expected + block.attn(expected, rope_freqs=rope)
            torch.testing.assert_close(actual[targets], expected[targets], rtol=1e-4, atol=1e-5)
            if stop < 4:
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            else:
                assert not actual[2:16].count_nonzero()
            run(current, .6)
            assert state.captured_steps == 2 and branch.valid_blocks == stop
            state.reset()
    print("PASS: full and partial INT4 replay, stereo positions and scheduled refresh")


def test_replay_attention_dispatch():
    for start, end in [(0, 4), (2, 6)]:
        check_replay(start, end)
    print("PASS: full and offset RoPE, live targets and ComfyUI attention override")


def check_replay(start, end):
    width, length = 5376, 9
    x = torch.randn(length, width)
    x[start].zero_()
    state = rk.RefKVCacheState()
    state.active_ref_start, state.active_ref_end = start, end
    state.active_total_len = length
    state.active_branch = int8_branch(1, end - start, width)
    state.prefetched_blocks = {0}
    state.copy_done_events = [object()]
    state.compute_done_events = [Mock()]
    state._schedule_prefetch_block = Mock()
    qrows, scales = rk._encode_int8(x[start:end])
    state.rows_gpu, state.scales_gpu = [qrows.flatten()], [scales]
    live = [i for i in range(length) if i < start or i >= end]
    dyn = x[live]
    expected_x = x.clone()
    expected_x[start:end] = qrows.float() * scales
    actual_x = rk._rebuild_input(dyn, start, state.active_branch.spans, qrows.flatten(), scales)
    torch.testing.assert_close(actual_x, expected_x)
    attn = SimpleNamespace(
        heads=2, head_dim=128, qkv_proj=torch.nn.Linear(width, 3*2*128, bias=False),
        q_norm=torch.nn.RMSNorm(128,eps=1e-6), k_norm=torch.nn.RMSNorm(128,eps=1e-6),
        out_proj=lambda x: x, comfy_attention=None)
    for module in (attn.qkv_proj, attn.q_norm, attn.k_norm):
        module.requires_grad_(False)
    angles = torch.randn(length, 48).repeat(1, 2)
    freq = rope_rotation_table(angles, torch.float32)
    calls = []
    def override(original, qc, kc, vc, heads, **options):
        calls.append((qc.shape[-2], kc.shape[-2], vc.shape[-2]))
        return rk._comfy_attn.attention_pytorch(qc, kc, vc, heads, **options)
    with patch.object(torch.cuda, 'current_stream', return_value=Mock()), \
         patch.object(rk, '_pause_malloc_graph', nullcontext), \
         patch.object(rk._comfy_attn, 'optimized_attention', rk._comfy_attn.attention_pytorch):
        replay = state._make_replay_attention(0, attn)
        output = replay(dyn, rope_freqs=freq, transformer_options={'optimized_attention_override':override})
    from comfy_kitchen.backends.eager.rope import rms_rope_split_half
    q,k,v = attn.qkv_proj(expected_x).view(length, 3, 2, 128).unbind(dim=1)
    q,k = rms_rope_split_half(q.unsqueeze(0), k.unsqueeze(0), freq, attn.q_norm.weight,
                              attn.k_norm.weight, epsilon=1e-6, rot_dim=96)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q[0,live].transpose(0,1), k[0].transpose(0,1), v.transpose(0,1)
    ).transpose(0,1).flatten(1)
    torch.testing.assert_close(output, expected)
    assert calls == [(len(live),length,length)]
    assert state.compute_done_events[0].record.call_count == 1

    # A backend can consume all three tensors before rejecting a shape.
    # The retry must rebuild them without pinning the first projection.
    def reject_after_take(attention, qc, kc, vc, options):
        from torch.multiprocessing.reductions import StorageWeakRef
        query, key, value = qc.take(), kc.take(), vc.take()
        storage = StorageWeakRef(key.untyped_storage())
        del query, key, value
        assert storage.expired()
        raise NotImplementedError("rectangular attention")

    with cpu_transfers(), patch.object(rk, "_decode_int8", side_effect=NotImplementedError("INT8")), \
            patch.object(rk, "_attention", side_effect=reject_after_take) as rejected, \
            patch.object(rk, "_project", wraps=rk._project) as project:
        actual = replay(dyn, rope_freqs=freq)
        assert state.use_torch_decode and state.use_sdpa
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(replay(dyn, rope_freqs=freq), expected)
        assert rejected.call_count == 1 and project.call_count == 3


@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_sparse_replay_layout():
    from comfy_kitchen.backends.eager.sol_attn import sol_attn as eager_sol

    torch.random.default_generator.manual_seed(29)
    attn = Attention(8, 2, 128, 1e-6, operations=torch.nn).requires_grad_(False)
    api = rk._comfy_attn
    # Span several 64-token routing blocks and end between block boundaries.
    length = 389
    inputs = torch.randn(length, 8)
    angles = torch.linspace(-.8, .8, length * 48).reshape(length, 48)
    rope = rope_rotation_table(angles.repeat(1, 2), torch.float32)
    for method in ("comfy_kitchen_spark", "comfy_kitchen_sol"):
        config = json.dumps({"attention": method, "keep_percent": 20., "tau": .7})
        with patch.object(api.comfy_kitchen, "sol_attn_is_available", return_value=True), \
             patch.object(api.model_management, "get_torch_device", return_value=torch.device("cpu")):
            attn.comfy_attention = api.ComfyAttention().with_config(torch.tensor(list(config.encode()), dtype=torch.uint8))
        assert attn.comfy_attention.method == method
        for start, end in [(0, 141), (17, 158)]:
            if start:
                # A patch can set the same preferred function without method metadata.
                attn.comfy_attention.method = None
            state = rk.RefKVCacheState()
            state.active_ref_start, state.active_ref_end = start, end
            state.active_branch = int8_branch(1, end - start, inputs.shape[1])
            state.prefetched_blocks = {0}
            state.copy_done_events, state.compute_done_events = [Mock()], [Mock()]
            state._schedule_prefetch_block = Mock()
            rows, scales = rk._encode_int8(inputs[start:end])
            state.rows_gpu, state.scales_gpu = [rows.flatten()], [scales]
            full = inputs.clone()
            full[start:end] = rows.float() * scales
            live = [i for i in range(length) if i < start or i >= end]
            calls = []

            def kernel(q, k, v, **kwargs):
                if kwargs["key_order_from"] is not None and q.shape != k.shape:
                    raise ValueError("sol_attn: a row order needs q and k of one length")
                assert q.shape == k.shape == v.shape == (1, length, 2, 128)
                assert kwargs["key_order_from"] == (0 if method == "comfy_kitchen_spark" else None)
                calls.append(q.clone())
                if method == "comfy_kitchen_sol":
                    return eager_sol(q, k, v, **kwargs)
                # SPARK key ordering is CUDA-only. Validate the dispatcher contract on CPU.
                assert kwargs["topk_ratio"] == .2
                return torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                ).transpose(1, 2)

            with cpu_transfers(), patch.object(api.comfy_kitchen, "sol_attn", kernel):
                expected = attn(full, rope_freqs=rope)[live]
                actual = state._make_replay_attention(0, attn)(inputs[live], rope_freqs=rope)
            assert len(calls) == 2 and not state.use_sdpa
            torch.testing.assert_close(calls[0], calls[1])
            torch.testing.assert_close(actual, expected)
    print("PASS: SOL and SPARK retain all packed rows during attention and return only live outputs")


@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_partial_roundtrip():
    torch.random.default_generator.manual_seed(101)
    # The next uncached block must receive all rows in the original order.
    # Include a live prefix, reference audio, target audio and target video.
    class Stack:
        def __init__(self):
            self.class_obj = SimpleNamespace(blocks=[
                SimpleNamespace(attn=Attention(8, 2, 4, 1e-6, operations=torch.nn))
                for _ in range(5)
            ])

        def __call__(self, pack, transformer_options):
            rows = pack["img"].clone()
            self.before = []
            for i, block in enumerate(self.class_obj.blocks):
                self.before.append(rows.clone())

                def original(args):
                    h = args["img"]
                    attn = args.get("attention", block.attn)
                    return {"img": h + attn(h, transformer_options=transformer_options)}

                rows = state.run_block(i, dict(pack, img=rows), {"original_block": original})["img"]
            return rows

    stack = Stack()
    for stop in (1, 2, 3, 5):
        state = prepared(5000, blocks=5, end_block=stop, cache_mode="all_refs", refresh_steps="2")
        a = sample_args(uuid=101)
        b = sample_args(uuid=202, tokens=9)

        def run(pack, sigma):
            to = pack["transformer_options"]
            to["sigmas"] = [sigma]
            return state.forward_wrapper(stack, pack, transformer_options=to)

        with cpu_transfers():
            result = run(a, 1.)
            branch = next(iter(state.branches.values()))
            assert branch.num_blocks == branch.valid_blocks == stop
            if stop < 5:
                saved = stack.before[stop][2:7].clone()
                assert torch.equal(branch.exit_cpu, saved)
                ptr = branch.exit_cpu.data_ptr()
            else:
                assert branch.exit_cpu is None
            run(b, 1.)
            assert state.slot_capacity == 9
            assert state.pinned_bytes == 2*9*12
            assert len(state.branches) == 2
            # A larger branch has replaced the shared buffers since a was captured.
            replay = run(a, .8)
            assert replay.shape == result.shape and torch.isfinite(replay).all()
            assert state.replayed_steps == 1
            if stop < 5:
                assert torch.equal(stack.before[stop][2:7], saved)
                assert stack.before[stop].shape == result.shape
            else:
                assert torch.count_nonzero(replay[2:7]) == 0
            torch.testing.assert_close(replay[:2], result[:2], rtol=.03, atol=.03)
            torch.testing.assert_close(replay[7:], result[7:], rtol=.03, atol=.03)
            before = state.host_bytes
            a["img"].add_(1.)
            run(a, .6)
            assert state.captured_steps == 3 and state.host_bytes == before
            if stop < 5:
                assert branch.exit_cpu.data_ptr() == ptr and not torch.equal(saved, branch.exit_cpu)
                assert torch.equal(branch.exit_cpu, stack.before[stop][2:7])
            run(a, .4)
            assert state.replayed_steps == 2
            state.reset()
            assert branch.nbytes == 0 and state.host_bytes == 0 and state.copy_stream is None
    print("PASS: end-to-end partial and full capture, alternate branches and in-place refresh")


def test_budget_shrinks_blocks():
    # Four bytes per hidden value in this CPU fixture. The limit fits exactly
    # two slots, three INT8 blocks with scales, and one unquantized exit.
    limit = (2 + 3) * 5 * 12 + 5 * 8 * 4
    with cpu_transfers():
        state = prepared(limit, blocks=10)
        state._begin_blocks(sample_args())
        branch = state.active_branch
        assert branch.num_blocks == 3 and branch.exit_cpu is not None
        assert state.host_bytes == limit
        state._begin_blocks(sample_args(tokens=90, uuid=2))
        assert state.active_mode is None
        assert state.slot_capacity == 5 and state.host_bytes == limit
        assert next(iter(state.branches.values())) is branch
    print("PASS: automatic block reduction never grows staging beyond the cap")


def test_backend_bypass():
    pack = sample_args()
    state = prepared(5000)
    state._begin_blocks(pack)
    assert "CUDA" in state.disabled_reason
    assert not state.branches and state.copy_stream is None

    cuda = SimpleNamespace(device=torch.device("cuda"), dtype=torch.bfloat16)
    with patch.object(rk, "_Container", None):
        assert rk._backend_issue(cuda)
    with patch.object(rk.comfy.quant_ops, "ck", None):
        assert rk._backend_issue(cuda)
    with patch.object(torch.ops.comfy_kitchen, "dequantize_int8_simple_dtype", None):
        assert rk._backend_issue(cuda)

    with cpu_transfers():
        for issue in [NotImplementedError("backend"), RuntimeError("no kernel image available"),
                      RuntimeError("Need to provide pin_memory allocator"), MemoryError("low RAM")]:
            state = prepared(5000)
            with patch.object(rk, "_encode_int8", side_effect=issue) as probe:
                state._begin_blocks(pack)
                state._begin_blocks(pack)
                assert state.disabled_reason and probe.call_count == 1
                assert not state.host_bytes and state.active_mode is None
        state = prepared(5000)
        with patch.object(rk, "_InputBranch", side_effect=RuntimeError("cannot allocate memory")):
            state._begin_blocks(pack)
        assert not state.host_bytes and state.pin_rows is None and not state.branches
        state = prepared(5000)
        with patch.object(rk, "_encode_int8", side_effect=RuntimeError("unexpected failure")):
            try:
                state._begin_blocks(pack)
            except RuntimeError as err:
                assert str(err) == "unexpected failure"
            else:
                raise AssertionError("unrelated device errors must propagate")

        # A registered kernel may reject a real input after the one-row probe.
        state = prepared(5000)
        state._begin_blocks(pack)
        native = Mock(return_value=pack["img"])
        capture = state._make_capture_attention(0, native)
        with patch.object(rk, "_encode_int8", side_effect=NotImplementedError("shape")):
            assert capture(pack["img"]) is pack["img"]
        assert state.active_mode is None and state.host_bytes == 0 and state.disabled_reason
        native.assert_called_once()
    print("PASS: CPU, missing APIs, rejected kernels and failed allocations bypass reference caching")


def test_no_reference_storage():
    for text in (64, 1024, 4096):
        for layout in (PackedLayout(text, 17, 34, 60, 93, keyframes=[]),
                       PackedLayout(text, 17, 34, 60, 93, refs=[]),
                       PackedLayout(text, 1, 34, 60, 0)):
            state = prepared(8000)
            with patch.object(rk, "_backend_issue", side_effect=AssertionError), \
                 patch.object(state, "_new_branch", side_effect=AssertionError):
                for i in range(5):
                    state.active_step_idx = i
                    state._begin_blocks(dict(layout=layout, transformer_options={},
                                             img=torch.empty(layout.seq_len, 8)))
            assert not state.host_bytes and not state.branches
    key = dict(resolved_frame_index=0, latent=torch.empty(1, 24, 2, 50, 40))
    layout = PackedLayout(48, 17, 50, 40, 93, keyframes=[key])
    assert rk._find_ref_span(layout, "all_refs", 512) == (48, 1048)
    assert rk._find_ref_span(layout, "refs_only_keep_guides", 512) is None
    print("PASS: text-only H3 layouts allocate no reference storage")


def test_live_prompt_default():
    # The speech test has 600 prompt tokens, one 500-token guide and 186 target audio tokens.
    key = dict(resolved_frame_index=0, latent=torch.empty(1, 24, 1, 50, 40))
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=None)] * 4)
    with cpu_transfers():
        for text in (1, 600, 4096):
            layout = PackedLayout(text, 17, 50, 40, 93, keyframes=[key])
            state = rk.RefKVCacheState().prepare([1., .8, .6, .4, .2, 0.], model)
            assert state.cache_mode == "all_refs" and state.min_ref_tokens == 448
            state.active_step_idx = 1
            img = torch.zeros(layout.seq_len, 256)
            args = dict(layout=layout, mod_segments=layout.segments, transformer_options={}, img=img)
            with patch.object(rk, "_probe_int4", wraps=rk._probe_int4) as int4, \
                 patch.object(rk, "_encode_int8", wraps=rk._encode_int8) as int8:
                state._begin_blocks(args)
                for probe in (int4, int8):
                    assert probe.call_args.args[0].data_ptr() == img[text].data_ptr()
            assert state.active_mode == "capture"
            assert (state.active_ref_start, state.active_ref_end) == (text, text + 500)
            assert state.active_branch.int4_rows == state.active_branch.ref_len == 500
            assert state.host_bytes == (4 + 2) * 500 * (128 + 4)
            state.active_branch.valid_blocks = 4
            state.active_step_idx = 2
            state._begin_blocks(args)
            assert state.active_mode == "replay"
            assert state.active_mod_indices == [
                (0, text, 0), (text, text + 186, 2), (text + 186, layout.seq_len - 500, 3)
            ]
            state.reset()
    for rows in (447, 448):
        layout = sample_args(tokens=rows, text=4096, kind="cond")["layout"]
        span = rk._find_ref_span(layout, state.cache_mode, state.min_ref_tokens)
        assert span == (None if rows < 448 else (4096, 4096 + rows))
    print("PASS: live prompts, 500-token portrait guide, stereo target offsets and reference threshold")


def test_accelerator_presets():
    for selection in (None, "Balanced", "Max Speed"):
        m = Mock()
        m.clone.return_value.model_options = {"transformer_options": {}}
        m.clone.return_value.model.diffusion_model.blocks = [Mock() for _ in range(50)]
        args = {} if selection is None else {"preset": selection}
        out, = mod.MiniMaxH3Accelerator.execute(m, **args).result
        assert out is m.clone.return_value
        options = out.model_options["transformer_options"]
        ref = options["h3_ref_kv_cache"]
        forecast = options["residual_forecast_cache"]
        fast = selection == "Max Speed"
        assert not ref.verbose and not forecast.verbose
        assert ref.clone().ram_limit_bytes == 16 * rk._GIB
        assert ref.cache_mode == "all_refs" and ref.min_ref_tokens == 448
        assert ref.start_step == 1 and out.set_model_patch_replace.call_count == 50
        assert ref.refresh_steps_str == ("none" if fast else "auto")
        assert forecast.preset_mode == (selection or "Balanced")
        assert forecast.subsample_factor == 8 and forecast.diff_beta == .25
        for steps in (6, 8, 12, 13, 20):
            state = forecast.clone()
            state.prepare([1 - i / steps for i in range(steps + 1)], DummyModelSampling(), DummyDM())
            assert state.step_skip_active == (steps > 6)
            # Match the schedule used for the six published comparisons.
            expected = (.45, .25, .80, 1)
            if steps > 12:
                expected = (.55, .20, .88, 3) if fast else (.45, .22, .85, 2)
            threshold, start, end, maximum = expected
            assert (state.eff_threshold, state.eff_max_consec) == (threshold, maximum)
            assert (state.start_sigma, state.end_sigma) == (1 - start, 1 - end)
    with unittest.TestCase().assertRaises(ValueError):
        mod.MiniMaxH3Accelerator.execute(Mock(), preset="unknown")
    print("PASS: Balanced and Max Speed keep the measured short and long schedules")


def test_reference_cache_only():
    model = Mock()
    clone = model.clone.return_value
    clone.model_options = {"transformer_options": {}}
    clone.model.diffusion_model.blocks = [Mock() for _ in range(50)]
    with patch.object(mod, "ResidualForecastState", side_effect=AssertionError("unexpected forecast")):
        out, = mod.MiniMaxH3Accelerator.execute(model, preset="Reference Cache Only").result
    assert out is clone
    options = out.model_options["transformer_options"]
    assert "residual_forecast_cache" not in options
    ref = options["h3_ref_kv_cache"]
    assert ref.cache_mode == "all_refs" and ref.min_ref_tokens == 448
    assert out.set_model_patch_replace.call_count == 50
    wrappers = mod.comfy.patcher_extension.WrappersMP
    assert [call.args for call in out.add_wrapper_with_key.call_args_list] == [
        (wrappers.OUTER_SAMPLE, "h3_ref_kv_cache", rk._ref_kv_outer_wrapper),
        (wrappers.DIFFUSION_MODEL, "h3_ref_kv_cache", rk._ref_kv_diff_wrapper),
    ]
    for steps, refresh in ((4, set()), (6, {3}), (20, {10})):
        state = ref.clone()
        state.prepare([1 - i / steps for i in range(steps + 1)], clone.model.diffusion_model)
        assert state.refresh_step_set == refresh
    print("PASS: Reference Cache Only installs only reference wrappers and uses automatic refresh")


def test_reference_only_without_eligible_references():
    model = Mock()
    clone = model.clone.return_value
    clone.model_options = {"transformer_options": {}}
    clone.model.diffusion_model.blocks = [Mock() for _ in range(2)]
    out, = mod.MiniMaxH3Accelerator.execute(model, preset="Reference Cache Only").result
    ref = out.model_options["transformer_options"]["h3_ref_kv_cache"]
    # A single 864 x 480 first frame supplies 405 tokens, below the 448-token minimum.
    key = dict(resolved_frame_index=0, latent=torch.empty(1, 24, 1, 30, 54))
    for keyframes in ([], [key]):
        layout = PackedLayout(64, 17, 30, 54, 93, keyframes=keyframes)
        args = dict(layout=layout, transformer_options={}, img=torch.empty(layout.seq_len, 8))
        state = ref.clone().prepare([1 - i / 20 for i in range(21)], clone.model.diffusion_model)
        with patch.object(rk, "_backend_issue", side_effect=AssertionError("unexpected backend probe")):
            for i, sigma in enumerate(state.sample_sigmas[:-1]):
                state.active_step_idx, state.active_sigma = i, sigma
                state._begin_blocks(args)
                assert state.active_mode is None
        assert state.full_steps == 20 and state.host_bytes == 0 and not state.branches

    # An incompatible model must never cause a fallback to step skipping.
    unsupported = Mock()
    unsupported.clone.return_value.model_options = {"transformer_options": {}}
    unsupported.clone.return_value.model.diffusion_model.blocks = []
    out, = mod.MiniMaxH3Accelerator.execute(unsupported, preset="Reference Cache Only").result
    assert out.model_options["transformer_options"] == {}
    out.add_wrapper_with_key.assert_not_called()
    out.set_model_patch_replace.assert_not_called()
    print("PASS: text only, small references and unsupported models keep all steps without a cache")


def test_reference_limits_and_cleanup():
    for limit in (0., .5, 16., 32.):
        m = Mock()
        m.model_options = {"transformer_options": {}}
        m.model.diffusion_model.blocks = [Mock() for _ in range(50)]
        attached = rk.attach_ref_kv_cache(m, ram_limit_gib=limit, end_block=7)
        assert attached == bool(limit)
        ref = m.model_options["transformer_options"].get("h3_ref_kv_cache")
        if not limit:
            assert ref is None and not m.set_model_patch_replace.called
            continue
        assert ref.clone().ram_limit_bytes == int(min(limit, 16.) * rk._GIB)
        assert m.set_model_patch_replace.call_count == 7
    state = prepared(3000)
    options = {"transformer_options": {"h3_ref_kv_cache": state}}
    guider = SimpleNamespace(model_options=options, model_patcher=SimpleNamespace(
        model=SimpleNamespace(diffusion_model=state.diffusion_model)))

    def fail(*args):
        trial = guider.model_options["transformer_options"]["h3_ref_kv_cache"]
        assert trial is not state
        trial._begin_blocks(sample_args())
        assert trial.host_bytes > 0
        captured.append(trial)
        raise ValueError("cancelled")

    captured = []
    with cpu_transfers():
        try:
            rk._ref_kv_outer_wrapper(Mock(class_obj=guider, side_effect=fail), None, None, None, [1., .5, 0.])
        except ValueError as exc:
            assert str(exc) == "cancelled"
    assert guider.model_options is options and captured[0].host_bytes == 0
    assert state.host_bytes == 0
    print("PASS: internal RAM limits, model restoration and cleanup on interruption")


def test_public_schema():
    extension = asyncio.run(mod.comfy_entrypoint())
    assert asyncio.run(extension.get_node_list()) == [mod.MiniMaxH3Accelerator]
    schema = mod.MiniMaxH3Accelerator.define_schema()
    assert schema.node_id == "MiniMaxH3Accelerator"
    assert schema.display_name == "MiniMax H3 Accelerator"
    assert {"H3 cache", "Ref-KV", "Residual Forecast"}.issubset(schema.search_aliases)
    assert [widget.id for widget in schema.inputs] == ["model", "preset"]
    assert schema.inputs[1].options == ["Balanced", "Max Speed", "Reference Cache Only"]
    assert schema.inputs[1].default == "Balanced" and schema.inputs[1].display_name == "Preset"
    assert all(widget.tooltip and not widget.advanced for widget in schema.inputs)
    assert len(schema.outputs) == 1
    print("PASS: one MODEL node, three preset choices and no Advanced inputs")


if __name__ == "__main__":
    torch.manual_seed(101)
    torch.set_num_threads(2)
    tests = [fn for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    with torch.inference_mode():
        for test in tests:
            test()
    print(f"ALL {len(tests)} CPU UNIT TESTS PASSED")
