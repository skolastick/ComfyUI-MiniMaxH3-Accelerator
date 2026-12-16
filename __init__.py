"""MiniMax H3 Accelerator for ComfyUI.

Residual Forecast estimates intermediate video and audio updates independently.
The reference cache stores visual inputs in 4 bits and reference audio in
INT8. H3 updates the prompt tokens on every model call.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import logging
import torch

import comfy.context_windows
import comfy.model_patcher
import comfy.patcher_extension
from comfy_api.latest import ComfyExtension, io

from .ref_kv_cache import attach_ref_kv_cache

try:
    from comfy.model_prefetch import pause_malloc_graph as _pause_malloc_graph
except (ImportError, AttributeError):
    _pause_malloc_graph = nullcontext

_MAX_WINDOW_SLOTS = 16

_BALANCED = "Balanced"
_MAX_SPEED = "Max Speed"
_REFERENCE_ONLY = "Reference Cache Only"
_PRESETS = (_BALANCED, _MAX_SPEED, _REFERENCE_ONLY)


def _time_shift_inv(sigma: float, shift: float) -> float:
    denom = shift + sigma * (1.0 - shift)
    if abs(denom) < 1e-8:
        return sigma
    return sigma / denom


def _window_key(transformer_options: dict):
    cw = transformer_options.get("context_window")
    if cw is None:
        return None
    index_list = getattr(cw, "index_list", None)
    if index_list is None:
        return id(cw)
    anchor = getattr(cw, "causal_anchor_index", None)
    guides = getattr(cw, "guide_frames_indices", None)
    return (tuple(index_list), anchor, tuple(guides) if guides else ())


class _WindowSlot:
    def __init__(self):
        self.reset()

    def reset(self):
        # None until the first pass of this conditioning batch sets a decision.
        self.skip_current: bool | None = None
        self.last_sigma = None
        self.last_shape = None
        self.consec_skips = 0
        self.diffs: dict[tuple, list] = {}
        self.reset_rate(None)

    def reset_rate(self, lead):
        self.lead = lead
        self.cum_rate = 0.0
        self.rel_trans_rate = None
        self.x_prev_sub = None
        self.y_prev_sub = None
        self.y_prev_norm = None


class ResidualForecastState:
    def __init__(
        self,
        reuse_threshold: float,
        start_percent: float,
        end_percent: float,
        diff_beta: float,
        max_consec_skips: int,
        subsample_factor: int,
        verbose: bool,
        preset_mode: str | None = None,
    ):
        self.reuse_threshold = reuse_threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.diff_beta = diff_beta
        self.max_consec_skips = max_consec_skips
        self.subsample_factor = subsample_factor
        self.verbose = verbose
        self.preset_mode = preset_mode
        self.reset()

    def reset(self):
        self.start_sigma = 1.0
        self.end_sigma = 0.0
        self.total_steps = 0
        self.sigma_shift_v = 12.0
        self.eff_threshold = self.reuse_threshold
        self.eff_max_consec = self.max_consec_skips
        self.step_skip_active = True
        self.evaluated = 0
        self.skipped = 0
        self.handoff_sigma = None
        self.in_separate_window = False
        self.slots: OrderedDict = OrderedDict()

    def begin_step(self):
        for slot in self.slots.values():
            slot.skip_current = None

    def _get_slot(self, key) -> _WindowSlot:
        slot = self.slots.get(key)
        if slot is not None:
            self.slots.move_to_end(key)
            return slot
        if len(self.slots) >= _MAX_WINDOW_SLOTS:
            self.slots.popitem(last=False)
        slot = _WindowSlot()
        self.slots[key] = slot
        return slot

    def clone(self):
        return ResidualForecastState(
            self.reuse_threshold,
            self.start_percent,
            self.end_percent,
            self.diff_beta,
            self.max_consec_skips,
            self.subsample_factor,
            self.verbose,
            preset_mode=self.preset_mode,
        )

    def prepare(self, sigmas, model_sampling, diffusion_model, transformer_options=None, context_handler=None):
        self.reset()
        self.total_steps = max(1, len(sigmas) - 1)
        if isinstance(context_handler, comfy.context_windows.IndexListContextHandler):
            # ComfyUI uses the last prediction from each separate pass as the
            # next window's overlap. The last sigma in its slice is the endpoint.
            steps = min(getattr(context_handler, "sequential_steps", 0), len(sigmas) - 1)
            if steps > 0:
                self.handoff_sigma = float(sigmas[steps - 1])
        eff_start = self.start_percent
        eff_end = self.end_percent
        self.eff_threshold = self.reuse_threshold
        self.eff_max_consec = self.max_consec_skips
        self.step_skip_active = True

        if self.preset_mode is not None:
            if self.total_steps <= 6:
                self.step_skip_active = False
                logging.info(
                    f"Residual Forecast ({self.preset_mode}): auto-disabled step skipping for "
                    f"{self.total_steps}-step schedule."
                )
            elif self.total_steps > 12:
                if self.preset_mode == _BALANCED:
                    self.eff_threshold = 0.45
                    eff_start = 0.22
                    eff_end = 0.85
                    self.eff_max_consec = 2
                elif self.preset_mode == _MAX_SPEED:
                    self.eff_threshold = 0.55
                    eff_start = 0.20
                    eff_end = 0.88
                    self.eff_max_consec = 3

        self.start_sigma = float(model_sampling.percent_to_sigma(eff_start))
        self.end_sigma = float(model_sampling.percent_to_sigma(eff_end))
        default_shift = float(getattr(diffusion_model, "sigma_shift_video", 12.0))
        to_shift = transformer_options.get("minimax_h3_sigma_shift_video") if isinstance(transformer_options, dict) else None
        self.sigma_shift_v = float(to_shift) if to_shift is not None else default_shift
        return self

    def _sub(self, x: torch.Tensor) -> torch.Tensor:
        if self.subsample_factor > 1:
            return x[..., ::self.subsample_factor, ::self.subsample_factor]
        return x

    def _predict_stream(self, x: torch.Tensor, hist: list, idx: int, base_t: float) -> torch.Tensor:
        t1, d1 = hist[-1][0], hist[-1][idx]
        if self.diff_beta != 0.0 and len(hist) >= 2:
            t0, d0 = hist[-2][0], hist[-2][idx]
            dt = t1 - t0
            if abs(dt) > 1e-8:
                alpha = max(-1.5, min(1.5, self.diff_beta * (base_t - t1) / dt))
                diff_hat = d1.float() + alpha * (d1.float() - d0.float())
                return (x.float() + diff_hat).to(x.dtype)
        return (x.float() + d1.float()).to(x.dtype)

    def _should_skip(self, slot, x_v, sigma_v, hist):
        if not (self.end_sigma + 1e-7 < sigma_v <= self.start_sigma + 1e-7):
            slot.cum_rate = 0.0
            return False
        if not hist or slot.rel_trans_rate is None or slot.y_prev_norm is None:
            return False
        x_sub = self._sub(x_v)
        if slot.x_prev_sub is None or slot.x_prev_sub.shape != x_sub.shape:
            return False
        change = (x_sub - slot.x_prev_sub).abs().mean()
        slot.cum_rate += (slot.rel_trans_rate * change / slot.y_prev_norm).item()
        if (slot.cum_rate < self.eff_threshold
                and (self.eff_max_consec <= 0 or slot.consec_skips < self.eff_max_consec)):
            return True
        slot.cum_rate = 0.0
        return False

    def forward_wrapper(self, executor, *args, **kwargs):
        transformer_options = kwargs.get("transformer_options")
        if not isinstance(transformer_options, dict):
            transformer_options = args[3] if len(args) > 3 and isinstance(args[3], dict) else args[-1]

        x_in = args[0]
        is_av = isinstance(x_in, (list, tuple))
        x_v = x_in[0] if is_av else x_in
        x_a = x_in[1] if is_av else None

        sigmas = transformer_options.get("sigmas")
        sigma_v = float(sigmas[0]) if sigmas is not None else float(args[1].flatten()[0]) / 1000.0
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_v))
        base_t = _time_shift_inv(sigma_v, shift_v)
        uuids = tuple(transformer_options.get("uuids", (0,)))
        slot = self._get_slot(_window_key(transformer_options))
        cur_shape = (tuple(x_v.shape), tuple(x_a.shape) if x_a is not None else None)

        with _pause_malloc_graph():
            if ((slot.last_shape is not None and slot.last_shape != cur_shape)
                    or (slot.last_sigma is not None and sigma_v > slot.last_sigma + 1e-5)):
                slot.reset()
            first_pass = slot.skip_current is None or slot.last_sigma != sigma_v
            slot.last_shape = cur_shape
            slot.last_sigma = sigma_v
            hist = slot.diffs.get(uuids)
            if first_pass:
                # A CFG batch can enter this wrapper once per branch. Only the
                # lead pass updates the rate estimate and consecutive-skip limit.
                if slot.lead != uuids:
                    slot.reset_rate(uuids)
                slot.skip_current = self.step_skip_active and self._should_skip(slot, x_v, sigma_v, hist)
                if (slot.skip_current and self.in_separate_window and is_av
                        and transformer_options.get("context_window") is None
                        and abs(sigma_v - self.handoff_sigma) < 1e-6):
                    slot.skip_current = False
                    slot.cum_rate = 0.0
                if slot.skip_current:
                    self.skipped += 1
                    slot.consec_skips += 1
                else:
                    self.evaluated += 1
                    slot.consec_skips = 0
            elif slot.skip_current and not hist:
                # A newly scheduled condition needs an evaluation. Count this
                # mixed step once and keep the lead pass's consecutive count.
                slot.skip_current = False
                self.skipped -= 1
                self.evaluated += 1

            if slot.skip_current:
                if self.verbose:
                    logging.info(f"Residual Forecast: SKIP (sigma={sigma_v:.4f}, cum={slot.cum_rate:.4f})")
                yv_hat = self._predict_stream(x_v, hist, 1, base_t)
                if is_av:
                    ya_hat = self._predict_stream(x_a, hist, 2, base_t)
                    if self.verbose and first_pass and self.skipped == 1:
                        logging.info(
                            "Residual Forecast: audio forecast shape=%s residual=%s output=%s",
                            tuple(x_a.shape), hist[-1][2].dtype, ya_hat.dtype,
                        )
                    return [yv_hat, ya_hat]
                return yv_hat

        out = executor(*args, **kwargs)
        if not self.step_skip_active:
            return out
        with _pause_malloc_graph():
            y_v = out[0] if is_av else out
            y_a = out[1] if is_av else None
            if first_pass:
                x_sub = self._sub(x_v)
                y_sub = self._sub(y_v)
                if slot.y_prev_norm is not None and slot.y_prev_sub is not None and slot.x_prev_sub is not None:
                    if x_sub.shape == slot.x_prev_sub.shape and y_sub.shape == slot.y_prev_sub.shape:
                        in_ch = (x_sub - slot.x_prev_sub).abs().mean()
                        out_ch = (y_sub - slot.y_prev_sub).abs().mean()
                        if in_ch.item() > 1e-8:
                            slot.rel_trans_rate = out_ch / in_ch
                slot.x_prev_sub = x_sub.detach().clone()
                slot.y_prev_sub = y_sub.detach().clone()
                slot.y_prev_norm = y_v.abs().mean().clamp(min=1e-6)

            dv = (y_v.float() - x_v.float()).to(y_v.dtype).detach().clone()
            # Keep the small stereo residual in FP32 until the forecast returns to the model.
            da = (y_a.float() - x_a.float()).detach() if is_av else None
            hlist = slot.diffs.setdefault(uuids, [])
            if hlist and hlist[-1][1].shape != dv.shape:
                hlist.clear()
            if hlist and abs(hlist[-1][0] - base_t) <= 1e-7:
                # Multistage corrector at the same sigma: overwrite instead of creating a zero-dt pair.
                hlist[-1] = (base_t, dv, da)
            else:
                hlist.append((base_t, dv, da))
                if len(hlist) > 2:
                    del hlist[0]
            if self.verbose:
                logging.info(f"Residual Forecast: ran H3 at sigma={sigma_v:.4f}")
        return out


def _res_calc_cond_wrapper(executor, *args, **kwargs):
    model_options = args[-1]
    state: ResidualForecastState = model_options["transformer_options"]["residual_forecast_cache"]
    # Native sequential sampling removes the handler only while sampling
    # windows separately. A short clip that fits one window keeps it.
    state.in_separate_window = state.handoff_sigma is not None and "context_handler" not in model_options
    state.begin_step()
    return executor(*args, **kwargs)


def _res_outer_wrapper(executor, *args, **kwargs):
    guider = executor.class_obj
    orig_model_options = guider.model_options
    try:
        guider.model_options = comfy.model_patcher.create_model_options_clone(orig_model_options)
        sigmas = args[3]
        state = guider.model_options["transformer_options"]["residual_forecast_cache"].clone()
        state.prepare(
            sigmas,
            guider.model_patcher.model.model_sampling,
            guider.model_patcher.model.diffusion_model,
            transformer_options=guider.model_options.get("transformer_options"),
            context_handler=guider.model_options.get("context_handler"),
        )
        guider.model_options["transformer_options"]["residual_forecast_cache"] = state
        return executor(*args, **kwargs)
    finally:
        state = guider.model_options["transformer_options"]["residual_forecast_cache"]
        total = state.evaluated + state.skipped
        speedup = total / max(1, state.evaluated)
        logging.info(
            f"Residual Forecast (th={state.eff_threshold}, beta={state.diff_beta}, max_consec={state.eff_max_consec}): "
            f"evaluated {state.evaluated}/{total} steps, skipped {state.skipped} ({speedup:.2f}x)"
        )
        state.reset()
        guider.model_options = orig_model_options


def _res_diff_wrapper(executor, *args, **kwargs):
    transformer_options = kwargs.get("transformer_options")
    if not isinstance(transformer_options, dict):
        transformer_options = args[3] if len(args) > 3 and isinstance(args[3], dict) else args[-1]
    state: ResidualForecastState = transformer_options["residual_forecast_cache"]
    return state.forward_wrapper(executor, *args, **kwargs)


class MiniMaxH3Accelerator(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3Accelerator",
            display_name="MiniMax H3 Accelerator",
            search_aliases=["H3 Accelerator", "H3 cache", "Ref-KV", "Residual Forecast"],
            description=(
                "Speed up MiniMax H3 video generation and image edits. "
                "Connect the MODEL output to the guider or sampler and to any scheduler that uses a model. "
                "The node adapts to your inputs and step count."
            ),
            category="model/patch/minimax",
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="Connect the H3 model after LoRAs, attention patches and context windows.",
                ),
                io.Combo.Input(
                    "preset",
                    display_name="Preset",
                    options=list(_PRESETS),
                    default=_BALANCED,
                    tooltip=(
                        "Start with Balanced. Max Speed can skip more steps. "
                        "Reference Cache Only keeps every step and reuses calculations for reference images, video or audio. "
                        "It has no effect without a reference. All presets can change details and sound."
                    ),
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, preset=_BALANCED) -> io.NodeOutput:
        if preset not in _PRESETS:
            raise ValueError(f"Unknown MiniMax H3 Accelerator preset: {preset!r}")

        m = model.clone()
        attach_ref_kv_cache(m, refresh_steps="none" if preset == _MAX_SPEED else "auto")
        if preset == _REFERENCE_ONLY:
            return io.NodeOutput(m)

        m.model_options["transformer_options"]["residual_forecast_cache"] = ResidualForecastState(
            reuse_threshold=0.45,
            start_percent=0.25,
            end_percent=0.80,
            diff_beta=0.25,
            max_consec_skips=1,
            subsample_factor=8,
            verbose=False,
            preset_mode=preset,
        )
        wrappers = comfy.patcher_extension.WrappersMP
        m.add_wrapper_with_key(wrappers.OUTER_SAMPLE, "residual_forecast_cache", _res_outer_wrapper)
        m.add_wrapper_with_key(wrappers.CALC_COND_BATCH, "residual_forecast_cache", _res_calc_cond_wrapper)
        m.add_wrapper_with_key(wrappers.DIFFUSION_MODEL, "residual_forecast_cache", _res_diff_wrapper)
        return io.NodeOutput(m)


class MiniMaxH3AcceleratorExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3Accelerator]


async def comfy_entrypoint() -> MiniMaxH3AcceleratorExtension:
    return MiniMaxH3AcceleratorExtension()
