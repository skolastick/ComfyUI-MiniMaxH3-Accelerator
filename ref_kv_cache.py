"""Mixed-precision reference caching for MiniMax H3.

Cache visual references as packed INT4 and reference audio as INT8.
Prompt text and target audio and video stay live on every model call.
Rebuild the complete input to the fused QKV projection on replay. Dense
attention uses live queries only. SOL and SPARK keep the full sequence.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import logging
import math
import sys
from typing import NamedTuple

import torch

import comfy.ldm.modules.attention as _comfy_attn
import comfy.model_management
import comfy.model_patcher
import comfy.patcher_extension
import comfy.quant_ops

_ORIG_OPT_ATTN = getattr(_comfy_attn, "optimized_attention", None)
_Container = getattr(_comfy_attn, "AttentionTensorContainer", None)


def _get_optimized_attention():
    """Resolve optimized_attention dynamically so runtime monkeypatches and overrides both apply."""
    mm = sys.modules.get("comfy.ldm.minimax.model")
    fn = getattr(mm, "optimized_attention", None) if mm is not None else None
    if fn is not None and fn is not _ORIG_OPT_ATTN:
        return fn
    return getattr(_comfy_attn, "optimized_attention", None)


try:
    from comfy.model_prefetch import pause_malloc_graph as _pause_malloc_graph
except (ImportError, AttributeError):
    _pause_malloc_graph = nullcontext


try:
    from comfy_kitchen.backends.eager.convrot_w4a4 import dequantize_convrot_w4a4_weight as _eager_int4
except ImportError:
    _eager_int4 = None


_VISUAL_KINDS = frozenset(("ref_img", "cond"))
_ROTATION_GROUP = 256
_REF_KINDS_ALL = frozenset(("ref_img", "ref_audio", "cond", "cond_audio"))
_REF_KINDS_NO_GUIDES = frozenset(("ref_img", "ref_audio"))
DEFAULT_REF_CACHE_MODE = "all_refs"
# A 640 x 800 first frame has 500 guide tokens. Prompt tokens do not count.
DEFAULT_MIN_REF_TOKENS = 448
MAX_CACHE_GIB = 16
_GIB = 1 << 30
_HOST_RESERVE = 4 * _GIB
_MAX_BRANCHES = 4
_SLOTS = 2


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


def _find_ref_span(layout, cache_mode: str, min_ref_tokens: int):
    """Return contiguous (ref_start, ref_end) token span to cache, or None."""
    if layout is None or not hasattr(layout, "segments"):
        return None
    segs = layout.segments

    if cache_mode == "video_only":
        pos_t = getattr(layout, "position_ids", None)
        ref_start = None
        ref_end = None
        for a, b, kind in segs:
            if kind in _REF_KINDS_ALL:
                is_multi_frame = (
                    pos_t is not None and b > a and float(pos_t[a, 0]) != float(pos_t[b - 1, 0])
                )
                if ref_start is None:
                    if is_multi_frame or kind in ("ref_audio", "cond_audio"):
                        ref_start = a
                        ref_end = b
                else:
                    ref_end = b
            elif ref_start is not None:
                break
        if ref_start is not None and (ref_end - ref_start) >= min_ref_tokens:
            return (ref_start, ref_end)
        return None

    ref_kinds = _REF_KINDS_NO_GUIDES if cache_mode == "refs_only_keep_guides" else _REF_KINDS_ALL
    ref_start = None
    ref_end = None
    for a, b, kind in segs:
        if kind in ref_kinds:
            if ref_start is None:
                ref_start = a
            ref_end = b
        elif ref_start is not None:
            break

    if ref_start is not None and (ref_end - ref_start) >= min_ref_tokens:
        return (ref_start, ref_end)
    return None


def _dynamic_segment_indices(mod_segments, ref_start: int, ref_end: int, total_len: int):
    """Keep offsets and source indices only. A carried window can use graph-owned tensor rows."""
    ref_len = ref_end - ref_start
    dyn_len = total_len - ref_len
    dyn = []
    pos = 0
    for i, (a, b, _) in enumerate(mod_segments):
        if b <= ref_start:
            if a != pos:
                return None
            dyn.append((a, b, i))
            pos = b
        elif a >= ref_end:
            na, nb = a - ref_len, b - ref_len
            if na != pos:
                return None
            dyn.append((na, nb, i))
            pos = nb
        elif a >= ref_start and b <= ref_end:
            continue
        else:
            return None
    if pos != dyn_len:
        return None
    return dyn


def _resolve_refresh_steps(spec: str, total_steps: int, start_step: int) -> set[int]:
    cleaned = (spec or "").strip().lower()
    if cleaned in ("", "none", "off"):
        return set()
    if cleaned == "auto":
        mid = total_steps // 2
        if total_steps >= 6 and mid > start_step:
            return {mid}
        return set()
    out = set()
    for tok in cleaned.replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = int(tok)
            if v >= 0:
                out.add(v)
        except ValueError:
            pass
    return out


def _unsupported_kernel(error):
    if isinstance(error, NotImplementedError) or type(error).__module__ == "comfy_kitchen.exceptions":
        return True
    message = str(error).lower()
    return any(s in message for s in (
        "no kernel image", "not implemented for", "no available kernel",
        "not supported", "unsupported", "requires equal", "same sequence length",
    ))


def _backend_issue(x):
    """Check optional APIs before wrapping attention or allocating any host cache."""
    if x.device.type != "cuda" or torch.version.hip is not None:
        return "reference caching requires CUDA"
    if getattr(comfy.model_management, "in_training", False):
        return "reference caching is for inference"
    if _Container is None or not callable(_get_optimized_attention()):
        return "ComfyUI lacks the H3 attention API"
    ck = getattr(comfy.quant_ops, "ck", None)
    if not callable(getattr(ck, "quantize_int8_rowwise", None)):
        return "Comfy Kitchen lacks row-wise INT8 quantization"
    if not callable(getattr(torch.ops.comfy_kitchen, "dequantize_int8_simple_dtype", None)):
        return "Comfy Kitchen lacks INT8 input decoding"
    if not callable(getattr(ck, "rms_rope_split_half_", None)):
        return "Comfy Kitchen lacks H3 rotary embeddings"
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or x.dtype not in getattr(ck, "DTYPE_TO_CODE", {}):
        return f"unsupported H3 input type {x.dtype}"
    return None


def _encode_int8(x):
    rows, scales = comfy.quant_ops.ck.quantize_int8_rowwise(x)
    if (rows.dtype != torch.int8 or rows.shape != x.shape or scales.dtype != torch.float32
            or scales.shape != (x.shape[0], 1)):
        raise NotImplementedError("unexpected row-wise INT8 storage format")
    return rows, scales


def _decode_int8(rows, scales, dtype):
    return torch.ops.comfy_kitchen.dequantize_int8_simple_dtype(
        rows, scales, comfy.quant_ops.ck.DTYPE_TO_CODE[dtype]
    )


class _RowSpan(NamedTuple):
    """Row and byte offsets relative to the start of one cached block."""

    start: int
    end: int
    byte_start: int
    byte_end: int
    kind: str
    int4: bool = False


def _cache_spans(layout, start, end, width, *, visual_int4=True):
    """Pack only contiguous reference and guide rows."""
    spans = []
    cursor, offset = start, 0
    for a, b, kind in layout.segments:
        if b <= start or a >= end or a == b:
            continue
        if a != cursor or b <= a or b > end or kind not in _REF_KINDS_ALL:
            return ()
        int4 = visual_int4 and kind in _VISUAL_KINDS and width % _ROTATION_GROUP == 0
        stride = width // 2 if int4 else width
        stop = offset + (b - a) * stride
        spans.append(_RowSpan(a - start, b - start, offset, stop, kind, int4))
        cursor, offset = b, stop
    return tuple(spans) if cursor == end else ()


def _encode_int4(x):
    # ConvRot spreads outliers within a row before rounding pairs of values
    # into one byte. Each token keeps its own FP32 scale.
    rows, scales = comfy.quant_ops.ck.quantize_convrot_w4a4_weight(
        x, convrot_groupsize=_ROTATION_GROUP, stochastic_rounding=0
    )
    if (rows.dtype != torch.int8 or rows.shape != (x.shape[0], x.shape[1] // 2)
            or scales.dtype != torch.float32 or scales.numel() != x.shape[0]):
        raise NotImplementedError("unexpected ConvRot INT4 storage format")
    return rows, scales.view(-1, 1)


def _decode_int4(rows, scales, dtype, eager=False):
    if not eager:
        return comfy.quant_ops.ck.dequantize_convrot_w4a4_weight(
            rows, scales.view(-1), convrot_groupsize=_ROTATION_GROUP, output_dtype=dtype
        )
    # The eager backend retains a rotation matrix and expands its inputs to
    # FP32. Keep that matrix outside ComfyUI's allocation graph and bound the
    # temporary storage until this replay can switch to INT8.
    with _pause_malloc_graph():
        out = rows.new_empty((rows.shape[0], rows.shape[1] * 2), dtype=dtype)
        for start in range(0, rows.shape[0], 1024):
            chunk = slice(start, start + 1024)
            out[chunk].copy_(_eager_int4(
                rows[chunk], scales[chunk].view(-1), convrot_groupsize=_ROTATION_GROUP, output_dtype=dtype
            ))
        return out


def _probe_int4(x):
    ck = comfy.quant_ops.ck
    if (_eager_int4 is None or not callable(getattr(ck, "quantize_convrot_w4a4_weight", None))
            or not callable(getattr(ck, "dequantize_convrot_w4a4_weight", None))):
        raise NotImplementedError("Comfy Kitchen lacks ConvRot INT4 reference storage")
    rows, scales = _encode_int4(x)
    decoded = _decode_int4(rows, scales, x.dtype)
    if decoded.dtype != x.dtype or decoded.shape != x.shape:
        raise NotImplementedError("unexpected ConvRot INT4 decode format")


def _pack_rows(x, spans, data, scales):
    for span in spans:
        encode = _encode_int4 if span.int4 else _encode_int8
        packed, scale = encode(x[span.start:span.end])
        data[span.byte_start:span.byte_end].copy_(packed.reshape(-1))
        scales[span.start:span.end].copy_(scale)
        del packed, scale


def _rebuild_input(live, start, spans, data, scales, eager=False):
    """Insert the decoded reference rows between the two live slices."""
    pieces = [live[:start]] if start else []
    for span in spans:
        rows = data[span.byte_start:span.byte_end].view(span.end - span.start, -1)
        scale = scales[span.start:span.end]
        if span.int4:
            ref = _decode_int4(rows, scale, live.dtype, eager)
        elif eager:
            ref = (rows * scale).to(live.dtype)
        else:
            ref = _decode_int8(rows, scale, live.dtype)
        pieces.append(ref)
    pieces.append(live[start:])
    return torch.cat(pieces, dim=0)


def _live_rows(x, start, end):
    return x[end:] if start == 0 else torch.cat((x[:start], x[end:]), dim=0)


def _needs_aligned_queries(attn):
    # SOL places its dense diagonal by row number. SPARK also uses the query
    # order to group keys. Both require the original packed row positions here.
    preferred = attn.comfy_attention
    if getattr(preferred, "method", None) in ("comfy_kitchen_sol", "comfy_kitchen_spark"):
        return True
    sol = getattr(_comfy_attn, "attention_comfy_kitchen_sol", None)
    if sol is None:
        return False
    fn = getattr(preferred, "function", None) or _get_optimized_attention()
    return getattr(fn, "func", fn) is sol


def _project(attn, x, rope_freqs):
    s = x.shape[0]
    q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
    v = v.view(s, attn.heads, attn.head_dim)
    if rope_freqs is not None:
        q = q.view(1, s, attn.heads, attn.head_dim)
        k = k.view(1, s, attn.heads, attn.head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
        comfy.quant_ops.ck.rms_rope_split_half_(
            q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps,
            rot_dim=rope_freqs.shape[-3] * 2
        )
        return q[0], k[0], v
    q = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
    k = attn.k_norm(k.view(s, attn.heads, attn.head_dim))
    return q, k, v


def _attention(attn, q, k, v, transformer_options):
    return _get_optimized_attention()(
        q, k, v, attn.heads, preferred_attention=attn.comfy_attention,
        mask=None, skip_reshape=True, transformer_options=transformer_options
    )


def _fit_blocks(budget, requested, total, ref_len, width, element_size, data_bytes):
    """Budget excludes shared transfer buffers. A partial replay also needs the exit rows."""
    block_bytes = data_bytes + ref_len * 4
    if requested == total and total * block_bytes <= budget:
        return total
    exit_bytes = ref_len * width * element_size
    return max(0, min(requested, (budget - exit_bytes) // block_bytes))


def _branch_count(guider):
    # With CFG=1, ComfyUI usually omits the negative pass entirely.
    conditions = getattr(guider, "conds", {})
    if not isinstance(conditions, dict):
        return 1
    skip_negative = (getattr(guider, "cfg", 1.0) == 1.0
                     and not guider.model_options.get("disable_cfg1_optimization"))
    count = sum(len(items) for key, items in conditions.items()
                if items and not (key == "negative" and skip_negative))
    return max(1, min(count, _MAX_BRANCHES))


class _InputBranch:
    """Reference rows and per-token FP32 scales for one conditioning branch."""

    def __init__(self, num_blocks, spans, width, exit_dtype=None):
        self.num_blocks = num_blocks
        self.spans = spans
        ref_len = spans[-1].end
        self.ref_len = ref_len
        self.data_bytes = spans[-1].byte_end
        self.int4_rows = sum(s.end - s.start for s in spans if s.int4)
        self.rows_cpu = [torch.empty(self.data_bytes, dtype=torch.int8, device="cpu")
                         for _ in range(num_blocks)]
        self.scales_cpu = [torch.empty((ref_len, 1), dtype=torch.float32, device="cpu")
                           for _ in range(num_blocks)]
        self.nbytes = sum(t.nbytes for t in self.rows_cpu + self.scales_cpu)
        # Later uncached blocks need the exact hidden rows at this boundary.
        # Allocate them once so a refresh never holds two copies.
        self.exit_cpu = None
        if exit_dtype is not None:
            self.exit_cpu = torch.empty((ref_len, width), dtype=exit_dtype, device="cpu")
            self.nbytes += self.exit_cpu.nbytes
        self.valid_blocks = 0
        self.last_sigma = None
        self.last_step = -1
        self.refreshed_steps: set[int] = set()

    def clear(self):
        self.rows_cpu.clear()
        self.scales_cpu.clear()
        self.exit_cpu = None
        self.valid_blocks = 0
        self.last_sigma = None
        self.refreshed_steps.clear()
        self.nbytes = 0


class RefKVCacheState:
    def __init__(
        self,
        cache_mode: str = DEFAULT_REF_CACHE_MODE,
        start_step: int = 1,
        refresh_steps: str = "auto",
        ram_limit_gib: float = MAX_CACHE_GIB,
        end_block: int = 0,
        min_ref_tokens: int = DEFAULT_MIN_REF_TOKENS,
        verbose: bool = False,
    ):
        self.cache_mode = cache_mode
        self.start_step = int(start_step)
        self.refresh_steps_str = refresh_steps
        limit = float(ram_limit_gib)
        self.ram_limit_gib = min(MAX_CACHE_GIB, max(0.0, limit)) if math.isfinite(limit) else 0.0
        self.ram_limit_bytes = int(self.ram_limit_gib * _GIB)
        self.end_block = int(end_block)
        self.min_ref_tokens = int(min_ref_tokens)
        self.verbose = bool(verbose)
        self.reset()

    def clone(self):
        return RefKVCacheState(
            cache_mode=self.cache_mode,
            start_step=self.start_step,
            refresh_steps=self.refresh_steps_str,
            ram_limit_gib=self.ram_limit_gib,
            end_block=self.end_block,
            min_ref_tokens=self.min_ref_tokens,
            verbose=self.verbose,
        )

    def reset(self):
        if hasattr(self, "branches"):
            self._release_storage()
        self.sample_sigmas = None
        self.total_steps = 0
        self.refresh_step_set = set()
        self.num_blocks = 0
        self.total_model_blocks = 0
        self.diffusion_model = None
        self.copy_stream = None
        self.capture_ready_events = None
        self.d2h_done_events = None
        self.h2d_pin_done_events = None
        self.capture_pending = [None] * _SLOTS
        self.pin_rows = None
        self.pin_scales = None
        self.staging_sig = None
        self.int4_available = None
        self.byte_capacity = 0
        self.slot_capacity = 0
        self.pinned_bytes = 0
        self.peak_host_bytes = 0
        self.expected_branches = 1
        self.disabled_reason = None
        self.warned_limit = False
        self.use_sdpa = False
        self.use_torch_decode = False
        self.rows_gpu = None
        self.scales_gpu = None
        self.copy_done_events = None
        self.compute_done_events = None
        self.branches: OrderedDict = OrderedDict()
        self.last_unwindowed_sigma = None
        self.active_mode = None  # "capture" | "replay" | None
        self.active_branch: _InputBranch | None = None
        self.active_ref_start = 0
        self.active_ref_end = 0
        self.active_total_len = 0
        self.active_mod_indices = None
        self.active_step_idx = 0
        self.active_sigma = 1.0
        self.prefetched_blocks = set()
        self.full_steps = 0
        self.captured_steps = 0
        self.replayed_steps = 0

    def prepare(self, sigmas, diffusion_model, expected_branches=1):
        self.reset()
        self.expected_branches = max(1, min(expected_branches, _MAX_BRANCHES))
        self.sample_sigmas = [float(s) for s in sigmas] if sigmas is not None else []
        self.total_steps = max(1, len(self.sample_sigmas) - 1)
        self.refresh_step_set = _resolve_refresh_steps(self.refresh_steps_str, self.total_steps, self.start_step)
        self.diffusion_model = diffusion_model
        total_blocks = len(getattr(diffusion_model, "blocks", ()))
        self.total_model_blocks = total_blocks
        self.num_blocks = self._requested_blocks(total_blocks)
        return self

    def _requested_blocks(self, total):
        return min(self.end_block, total) if self.end_block > 0 else total

    def _resolve_step_index(self, sigma_v: float) -> int:
        if not self.sample_sigmas:
            return 0
        n = max(1, len(self.sample_sigmas) - 1)
        best_i = 0
        best_d = abs(self.sample_sigmas[0] - sigma_v)
        for i in range(1, n):
            d = abs(self.sample_sigmas[i] - sigma_v)
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    @property
    def host_bytes(self):
        return self.pinned_bytes + sum(b.nbytes for b in self.branches.values())

    def _release_storage(self):
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        self.pin_rows = self.pin_scales = self.rows_gpu = self.scales_gpu = None
        self.pinned_bytes = self.slot_capacity = self.byte_capacity = 0
        self.capture_pending = [None] * _SLOTS
        for branch in self.branches.values():
            branch.clear()
        self.branches.clear()
        self.active_branch = None
        self.active_mode = None

    def _disable(self, reason):
        self.disabled_reason = reason
        self.full_steps += 1
        self._release_storage()
        logging.warning("MiniMax H3 Accelerator: skipping reference caching for this sample (%s).", reason)

    def _warn_limit(self, blocks):
        if not self.warned_limit:
            self.warned_limit = True
            logging.info(
                "MiniMax H3 Accelerator: RAM budget allows %d/%d reference blocks for this branch "
                "(%.2f GiB limit, %.2f GiB in use).",
                blocks, self.num_blocks, self.ram_limit_gib, self.host_bytes / _GIB,
            )

    def _ensure_streams_and_staging(self, device, ref_len, data_bytes):
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(device=device)
            self.capture_ready_events = [torch.cuda.Event() for _ in range(_SLOTS)]
            self.d2h_done_events = [torch.cuda.Event() for _ in range(_SLOTS)]
            self.h2d_pin_done_events = [torch.cuda.Event() for _ in range(_SLOTS)]
            self.compute_done_events = [torch.cuda.Event() for _ in range(_SLOTS)]
            self.copy_done_events = [torch.cuda.Event() for _ in range(self.num_blocks)]

        if ref_len <= self.slot_capacity and data_bytes <= self.byte_capacity:
            return
        ref_len = max(ref_len, self.slot_capacity)
        data_bytes = max(data_bytes, self.byte_capacity)

        # CFG branches can have different reference lengths and formats. Reuse
        # slices of the largest slots and release smaller slots before growing.
        if self.slot_capacity:
            self.copy_stream.synchronize()
            self.pin_rows = self.pin_scales = self.rows_gpu = self.scales_gpu = None
            self.slot_capacity = self.pinned_bytes = 0

        def pair(shape, dtype, gpu=False):
            return [torch.empty(shape, dtype=dtype,
                                device=device if gpu else "cpu", pin_memory=not gpu)
                    for _ in range(_SLOTS)]

        self.pin_rows = pair((data_bytes,), torch.int8)
        self.pin_scales = pair((ref_len, 1), torch.float32)
        self.rows_gpu = pair((data_bytes,), torch.int8, True)
        self.scales_gpu = pair((ref_len, 1), torch.float32, True)
        self.byte_capacity = data_bytes
        self.slot_capacity = ref_len
        self.pinned_bytes = sum(t.nbytes for t in self.pin_rows + self.pin_scales)

    def _flush_capture_slot(self, slot: int):
        pending = self.capture_pending[slot]
        if pending is None:
            return
        branch, prev_idx = pending
        self.d2h_done_events[slot].synchronize()
        branch.rows_cpu[prev_idx].copy_(self.pin_rows[slot][:branch.data_bytes])
        branch.scales_cpu[prev_idx].copy_(self.pin_scales[slot][:branch.ref_len])
        branch.valid_blocks += 1
        self.capture_pending[slot] = None

    def _schedule_prefetch_block(self, block_idx: int, branch: _InputBranch):
        if block_idx >= branch.num_blocks or self.copy_stream is None:
            return
        slot = block_idx % _SLOTS
        n = branch.ref_len
        # The host can reach the next forward before the previous transfer ends.
        self.h2d_pin_done_events[slot].synchronize()
        self.pin_rows[slot][:branch.data_bytes].copy_(branch.rows_cpu[block_idx])
        self.pin_scales[slot][:n].copy_(branch.scales_cpu[block_idx])
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.compute_done_events[slot])
            self.rows_gpu[slot][:branch.data_bytes].copy_(self.pin_rows[slot][:branch.data_bytes], non_blocking=True)
            self.scales_gpu[slot][:n].copy_(self.pin_scales[slot][:n], non_blocking=True)
            self.h2d_pin_done_events[slot].record(self.copy_stream)
            self.copy_done_events[block_idx].record(self.copy_stream)
        self.prefetched_blocks.add(block_idx)

    def forward_wrapper(self, executor, *args, **kwargs):
        self.diffusion_model = executor.class_obj
        total_blocks = len(getattr(self.diffusion_model, "blocks", ()))
        self.total_model_blocks = total_blocks
        self.num_blocks = self._requested_blocks(total_blocks)
        transformer_options = kwargs.get("transformer_options")
        if not isinstance(transformer_options, dict):
            transformer_options = args[3] if len(args) > 3 and isinstance(args[3], dict) else args[-1]

        sigmas = transformer_options.get("sigmas")
        sigma_v = float(sigmas[0]) if sigmas is not None else float(args[1].flatten()[0]) / 1000.0
        self.active_sigma = sigma_v
        self.active_step_idx = self._resolve_step_index(sigma_v)
        self.active_mode = None
        self.active_branch = None
        self.active_mod_indices = None
        self.capture_pending = [None] * _SLOTS

        try:
            return executor(*args, **kwargs)
        finally:
            with _pause_malloc_graph():
                if self.active_mode == "capture":
                    for slot in range(_SLOTS):
                        self._flush_capture_slot(slot)
                self.active_mode = None
                self.active_branch = None
                self.active_mod_indices = None

    def _has_incompatible_block_patch(self, transformer_options: dict) -> bool:
        dit_patches = transformer_options.get("patches_replace", {}).get("dit")
        if not dit_patches:
            return False
        for i in range(1, max(1, self.num_blocks - 1)):
            patch = dit_patches.get(("double_block", i))
            if patch is not None and not isinstance(patch, _RefKVBlockPatch):
                return True
        return False

    def _use_int8(self, reason):
        self.int4_available = False
        logging.warning("MiniMax H3 Accelerator: using INT8 for visual references (%s).", reason)

    def _storage_layout(self, x, layout, start, end):
        # Resolve the codec before sizing either the cache or its transfer slots.
        spans = _cache_spans(layout, start, end, x.shape[1], visual_int4=self.int4_available is not False)
        if self.int4_available is None and any(s.int4 for s in spans):
            try:
                with _pause_malloc_graph():
                    _probe_int4(x[start:start + 1])
            except (TypeError, AttributeError, RuntimeError) as error:
                if isinstance(error, RuntimeError) and not _unsupported_kernel(error):
                    raise
                self._use_int8(error)
                return _cache_spans(layout, start, end, x.shape[1], visual_int4=False)
            self.int4_available = True
        return spans

    def _plan_branch(self, x, ref_len, data_bytes):
        """Reserve room for live branches, larger transfer slots and the rest of the PC."""
        width = x.shape[1]
        stored = self.host_bytes - self.pinned_bytes
        slots = _SLOTS * (max(self.byte_capacity, data_bytes) + max(self.slot_capacity, ref_len) * 4)
        limit = self.ram_limit_bytes
        if len(self.branches) >= _MAX_BRANCHES or stored + slots >= limit:
            return 0
        free = int(comfy.model_management.get_free_memory(torch.device("cpu")))
        limit = min(limit, self.host_bytes + max(0, free - _HOST_RESERVE))
        share = (limit - stored - slots) // max(1, self.expected_branches - len(self.branches))
        return _fit_blocks(share, self.num_blocks, self.total_model_blocks, ref_len, width, x.element_size(), data_bytes)

    def _new_branch(self, x, spans):
        ref_len, data_bytes = spans[-1].end, spans[-1].byte_end
        # Only reclaim inactive branches. Replacing the other half of a CFG pair
        # would force both halves to recapture on every evaluation.
        count = self._plan_branch(x, ref_len, data_bytes)
        while count < self.num_blocks and self.branches:
            key, old = next(iter(self.branches.items()))
            if old.last_step >= self.active_step_idx - 1:
                break
            self.branches.pop(key).clear()
            count = self._plan_branch(x, ref_len, data_bytes)
        if count < self.num_blocks:
            self._warn_limit(count)
        if not count:
            return None

        sig = (x.device, x.dtype, x.shape[1])
        if self.staging_sig is None:
            # Operator registration alone does not guarantee a kernel for this GPU.
            probe = x[self.active_ref_start:self.active_ref_start + 1]
            rows, scales = _encode_int8(probe)
            decoded = _decode_int8(rows, scales, x.dtype)
            if decoded.dtype != x.dtype or decoded.shape != probe.shape:
                raise NotImplementedError("unexpected INT8 decode format")
            self.staging_sig = sig
        elif sig != self.staging_sig:
            raise NotImplementedError("device or activation format changed during sampling")

        self._ensure_streams_and_staging(x.device, ref_len, data_bytes)
        exit_dtype = x.dtype if count < self.total_model_blocks else None
        return _InputBranch(count, spans, x.shape[1], exit_dtype)

    def _due_refreshes(self, branch: _InputBranch | None, step_idx: int) -> set[int]:
        # Forecasts can skip a requested step. The next capture covers all overdue refreshes.
        return {s for s in self.refresh_step_set
                if s <= step_idx and (branch is None or s not in branch.refreshed_steps)}

    def _begin_blocks(self, args: dict):
        layout = args.get("layout")
        to = args["transformer_options"]
        x = args["img"]
        device = x.device
        if self.disabled_reason is not None or not self.num_blocks or not self.ram_limit_bytes:
            self.active_mode = None
            self.full_steps += 1
            return

        if self._has_incompatible_block_patch(to):
            self._disable("another patch replaces an intermediate H3 block")
            return

        # A late decoder rejection finishes the active replay in eager mode.
        # Release its packed branches before budgeting a fresh INT8 capture.
        if self.int4_available is False and any(b.int4_rows for b in self.branches.values()):
            with _pause_malloc_graph():
                self._release_storage()
            self.use_torch_decode = False

        wkey = _window_key(to)
        sigma_v = self.active_sigma
        # Sequential context windows (sample_sequential) strip context_window and reset sigmas per window.
        if wkey is None:
            if self.last_unwindowed_sigma is not None and sigma_v > self.last_unwindowed_sigma + 1e-5:
                stale = [k for k in self.branches if k[0] is None]
                for k in stale:
                    self.branches.pop(k).clear()
                if self.verbose and stale:
                    logging.info(f"RefKVCache: cleared {len(stale)} branch(es) on sigma reset (sequential window)")
            self.last_unwindowed_sigma = sigma_v

        step_idx = self.active_step_idx
        if step_idx < self.start_step:
            self.active_mode = None
            self.full_steps += 1
            if self.verbose:
                logging.info(f"RefKVCache: FULL step {step_idx}/{self.total_steps} (< start_step={self.start_step})")
            return

        span = _find_ref_span(layout, self.cache_mode, self.min_ref_tokens)
        if span is None:
            self.active_mode = None
            self.full_steps += 1
            if self.verbose and step_idx == self.start_step:
                logging.info("RefKVCache: FULL step %d/%d (no eligible reference span)", step_idx, self.total_steps)
            return
        ref_start, ref_end = span
        total_len = x.shape[0]
        ref_len = ref_end - ref_start
        if ref_start < 0 or ref_len <= 0 or ref_end > total_len or ref_len == total_len:
            self.active_mode = None
            return

        if self.staging_sig is None:
            reason = _backend_issue(x)
            if reason:
                self._disable(reason)
                return
        rope = args.get("rope_freqs")
        if (x.ndim != 2 or not x.shape[1] or "mod_segments" not in args or not hasattr(layout, "signature")
                or (rope is not None and (rope.ndim < 3 or rope.shape[1] != total_len))):
            self._disable("incompatible H3 packed tokens")
            return

        indices = _dynamic_segment_indices(args["mod_segments"], ref_start, ref_end, total_len)
        if indices is None:
            self.active_mode = None
            return

        self.active_ref_start = ref_start
        self.active_ref_end = ref_end
        self.active_total_len = total_len

        uuids = tuple(to.get("uuids", (0,)))
        try:
            spans = self._storage_layout(x, layout, ref_start, ref_end)
        except (MemoryError, torch.OutOfMemoryError) as error:
            self._disable(str(error))
            return
        if not spans:
            self._disable("unsupported reference layout")
            return
        bkey = (wkey, uuids, layout.signature, span, device, x.dtype, x.shape[1], spans)
        branch = self.branches.get(bkey)
        if branch is not None and branch.last_sigma is not None and sigma_v > branch.last_sigma + 1e-5:
            self.branches.pop(bkey).clear()
            branch = None
        elif branch is not None:
            self.branches.move_to_end(bkey)

        with _pause_malloc_graph():
            if branch is None:
                try:
                    branch = self._new_branch(x, spans)
                except (MemoryError, OSError, RuntimeError, TypeError, AttributeError) as error:
                    # Only the probe and buffer allocation run inside this handler.
                    # Never hide a model error or a failed CUDA context.
                    if isinstance(error, RuntimeError) and not (
                        isinstance(error, torch.OutOfMemoryError) or _unsupported_kernel(error)
                        or any(s in str(error).lower() for s in
                               ("out of memory", "allocate memory", "pin_memory", "pinned memory"))
                    ):
                        raise
                    self._disable(str(error))
                    return
                if branch is None:
                    self.active_mode = None
                    self.full_steps += 1
                    return
                self.branches[bkey] = branch
                self.peak_host_bytes = max(self.peak_host_bytes, self.host_bytes)
            branch.last_step = step_idx
            branch.last_sigma = sigma_v
            self.active_branch = branch
            due_refreshes = self._due_refreshes(branch, step_idx)
            if branch.valid_blocks != branch.num_blocks or due_refreshes:
                branch.valid_blocks = 0
                branch.refreshed_steps.update(due_refreshes)
                self.active_mode = "capture"
                self.captured_steps += 1
                if self.verbose:
                    audio_spans = [(a, b) for a, b, kind in layout.segments if kind == "audio"]
                    audio_tokens = sum(b - a for a, b in audio_spans)
                    cached_audio = sum(max(0, min(b, ref_end) - max(a, ref_start)) for a, b in audio_spans)
                    codec = "visual_int4" if branch.int4_rows else "input_int8"
                    logging.info(
                        f"RefKVCache: CAPTURE step {step_idx}/{self.total_steps} "
                        f"(ref=[{ref_start}:{ref_end}] {ref_len}/{total_len} tokens, blocks=0..{branch.num_blocks - 1}, "
                        f"{codec}, int4_rows={branch.int4_rows}, int8_rows={ref_len - branch.int4_rows}, "
                        f"refreshes={sorted(due_refreshes)}, branch_bytes={branch.nbytes}, "
                        f"pinned_bytes={self.pinned_bytes}, host_bytes={self.host_bytes}, "
                        f"dynamic_target_audio={audio_tokens - cached_audio}/{audio_tokens})"
                    )
            else:
                self.active_mod_indices = indices
                self.active_mode = "replay"
                self.replayed_steps += 1
                cur = torch.cuda.current_stream(device)
                for event in self.compute_done_events:
                    event.record(cur)
                self.prefetched_blocks.clear()
                self._schedule_prefetch_block(0, branch)
                if self.verbose:
                    logging.info(
                        f"RefKVCache: REPLAY step {step_idx}/{self.total_steps} "
                        f"(dyn={total_len - ref_len}/{total_len} tokens, blocks=0..{branch.num_blocks - 1})"
                    )

    def _make_capture_attention(self, block_index: int, attn):
        state = self
        ref_start = self.active_ref_start
        ref_end = self.active_ref_end
        branch = self.active_branch
        slot = block_index % _SLOTS

        def capture_attn(x, rope_freqs=None, transformer_options={}):
            with _pause_malloc_graph():
                cur = torch.cuda.current_stream(x.device)
                state._flush_capture_slot(slot)
                try:
                    n = branch.ref_len
                    cap_rows = state.rows_gpu[slot][:branch.data_bytes]
                    cap_scales = state.scales_gpu[slot][:n]
                    _pack_rows(x[ref_start:ref_end], branch.spans, cap_rows, cap_scales)
                except RuntimeError as error:
                    if not _unsupported_kernel(error):
                        raise
                    state.captured_steps -= 1
                    if branch.int4_rows:
                        # Keep this full evaluation. Retry capture on the next call
                        # so no branch ever mixes blocks from two storage layouts.
                        state._use_int8(error)
                        state.full_steps += 1
                        state._release_storage()
                    else:
                        state._disable(str(error))
                else:
                    ready_ev = state.capture_ready_events[slot]
                    ready_ev.record(cur)
                    with torch.cuda.stream(state.copy_stream):
                        state.copy_stream.wait_event(ready_ev)
                        state.pin_rows[slot][:branch.data_bytes].copy_(cap_rows, non_blocking=True)
                        state.pin_scales[slot][:n].copy_(cap_scales, non_blocking=True)
                        state.d2h_done_events[slot].record(state.copy_stream)
                    state.capture_pending[slot] = (branch, block_index)

            return attn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        return capture_attn

    def _make_replay_attention(self, block_index: int, attn):
        state = self
        ref_start = self.active_ref_start
        ref_end = self.active_ref_end
        branch = self.active_branch
        slot = block_index % _SLOTS

        def replay_attn(x_dyn, rope_freqs=None, transformer_options={}):
            cur = torch.cuda.current_stream(x_dyn.device)
            if block_index not in state.prefetched_blocks:
                with _pause_malloc_graph():
                    state._schedule_prefetch_block(block_index, branch)
            cur.wait_event(state.copy_done_events[block_index])

            with _pause_malloc_graph():
                state._schedule_prefetch_block(block_index + 1, branch)

            n = branch.ref_len
            rows = state.rows_gpu[slot][:branch.data_bytes]
            scales = state.scales_gpu[slot][:n]
            # The next prefetch uses the other slot. These rows stay valid
            # until we finish this block, including a one-time backend retry.
            while True:
                try:
                    x_full = _rebuild_input(x_dyn, ref_start, branch.spans, rows, scales,
                                            eager=state.use_torch_decode)
                except RuntimeError as error:
                    if state.use_torch_decode or not _unsupported_kernel(error):
                        raise
                    state.use_torch_decode = True
                    if branch.int4_rows:
                        state._use_int8(error)
                    else:
                        logging.warning("MiniMax H3 Accelerator: using PyTorch for INT8 decoding (%s).", error)
                    continue
                state.compute_done_events[slot].record(cur)
                q, k, v = _project(attn, x_full, rope_freqs)
                del x_full
                aligned = not state.use_sdpa and _needs_aligned_queries(attn)
                if not aligned:
                    q = _live_rows(q, ref_start, ref_end)
                # Transfer ownership so attention can free the original projection
                # as soon as it has quantized Q, K and V.
                q, k, v = (_Container(t.transpose(0, 1).unsqueeze(0)) for t in (q, k, v))
                if state.use_sdpa:
                    out = torch.nn.functional.scaled_dot_product_attention(
                        q.take(), k.take(), v.take()
                    ).transpose(1, 2).flatten(2)
                    break
                try:
                    out = _attention(attn, q, k, v, transformer_options)
                    break
                except RuntimeError as error:
                    if not _unsupported_kernel(error):
                        raise
                    # A backend may already have consumed every container.
                    # Rebuild QKV once instead of retaining it on every call.
                    state.use_sdpa = True
                    logging.warning("MiniMax H3 Accelerator: using PyTorch attention during replay (%s).", error)
                del q, k, v
            out = out.squeeze(0)
            if aligned:
                out = _live_rows(out, ref_start, ref_end)
            return attn.out_proj(out)

        return replay_attn

    def run_block(self, block_index: int, args: dict, extra_args: dict, previous=None):
        if block_index == 0:
            self._begin_blocks(args)

        mode = self.active_mode
        branch = self.active_branch
        if mode is None or branch is None or block_index >= branch.num_blocks:
            if previous is None:
                return extra_args["original_block"](args)
            return previous(args, extra_args)

        block = self.diffusion_model.blocks[block_index]
        ref_start = self.active_ref_start
        ref_end = self.active_ref_end

        if mode == "capture":
            call_args = dict(args)
            call_args["attention"] = self._make_capture_attention(block_index, block.attn)
            if previous is None:
                out = extra_args["original_block"](call_args)
            else:
                out = previous(call_args, extra_args)
            if block_index == branch.num_blocks - 1 and branch.exit_cpu is not None:
                with _pause_malloc_graph():
                    branch.exit_cpu.copy_(out["img"][ref_start:ref_end].detach())
            return out

        h = args["img"]
        if block_index == 0:
            with _pause_malloc_graph():
                if ref_start > 0:
                    h = torch.cat([h[:ref_start], h[ref_end:]], dim=0)
                else:
                    h = h[ref_end:].clone()

        call_args = dict(args)
        call_args["img"] = h
        # Borrow the model's rows only inside this block. Releasing a retained mask tensor
        # while ComfyUI's allocation graph is paused can abort the second window.
        segments = args["mod_segments"]
        call_args["mod_segments"] = [(a, b, segments[i][2]) for a, b, i in self.active_mod_indices]
        # Projection recomputes Q and K with the full packed RoPE table.
        call_args["attention"] = self._make_replay_attention(block_index, block.attn)

        if previous is None:
            out = extra_args["original_block"](call_args)
        else:
            out = previous(call_args, extra_args)

        if block_index == branch.num_blocks - 1:
            with _pause_malloc_graph():
                h_dyn = out["img"]
                h_full = torch.empty(
                    (self.active_total_len, h_dyn.shape[1]),
                    dtype=h_dyn.dtype,
                    device=h_dyn.device,
                )
                if ref_start > 0:
                    h_full[:ref_start].copy_(h_dyn[:ref_start])
                if branch.exit_cpu is not None:
                    h_full[ref_start:ref_end].copy_(branch.exit_cpu)
                else:
                    # H3 reads only the targets after its last block.
                    h_full[ref_start:ref_end].zero_()
                h_full[ref_end:].copy_(h_dyn[ref_start:])
                out = dict(out)
                out["img"] = h_full
        return out


class _RefKVBlockPatch:
    def __init__(self, block_index: int, previous=None):
        self.block_index = block_index
        self.previous = previous

    def __call__(self, args, extra_args):
        state: RefKVCacheState = args["transformer_options"]["h3_ref_kv_cache"]
        return state.run_block(self.block_index, args, extra_args, previous=self.previous)

    def to(self, device_or_dtype):
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def cleanup(self):
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()

    def models(self):
        if hasattr(self.previous, "models"):
            return self.previous.models()
        return []


def _ref_kv_outer_wrapper(executor, *args, **kwargs):
    guider = executor.class_obj
    original = guider.model_options
    options = comfy.model_patcher.create_model_options_clone(original)
    state = options["transformer_options"]["h3_ref_kv_cache"].clone()
    sigmas = args[3] if len(args) > 3 else kwargs["sigmas"]
    state.prepare(sigmas, guider.model_patcher.model.diffusion_model, _branch_count(guider))
    options["transformer_options"]["h3_ref_kv_cache"] = state
    guider.model_options = options
    try:
        return executor(*args, **kwargs)
    finally:
        guider.model_options = original
        logging.info(
            f"RefKVCache (mode={state.cache_mode}, start={state.start_step}, refresh={state.refresh_steps_str}, "
            f"end_block={state.end_block}, peak_host_bytes={state.peak_host_bytes}): "
            f"full={state.full_steps}, captured={state.captured_steps}, replayed={state.replayed_steps}"
        )
        state.reset()


def _ref_kv_diff_wrapper(executor, *args, **kwargs):
    transformer_options = kwargs.get("transformer_options")
    if not isinstance(transformer_options, dict):
        transformer_options = args[3] if len(args) > 3 and isinstance(args[3], dict) else args[-1]
    state: RefKVCacheState = transformer_options["h3_ref_kv_cache"]
    return state.forward_wrapper(executor, *args, **kwargs)


def attach_ref_kv_cache(
    m,
    *,
    cache_mode: str = DEFAULT_REF_CACHE_MODE,
    start_step: int = 1,
    refresh_steps: str = "auto",
    ram_limit_gib: float = MAX_CACHE_GIB,
    end_block: int = 0,
    min_ref_tokens: int = DEFAULT_MIN_REF_TOKENS,
    verbose: bool = False,
) -> bool:
    """Attach the input cache only to a compatible MiniMax H3 block stack."""
    if not math.isfinite(ram_limit_gib) or ram_limit_gib <= 0:
        return False
    dm = getattr(getattr(m, "model", None), "diffusion_model", None)
    blocks = getattr(dm, "blocks", None)
    if not blocks:
        return False

    num_blocks = len(blocks)
    blocks_replace = m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    patch_blocks = min(int(end_block), num_blocks) if int(end_block) > 0 else num_blocks
    for i in range(patch_blocks):
        attn = getattr(blocks[i], "attn", None)
        if not callable(attn) or not all(hasattr(attn, key) for key in (
            "heads", "head_dim", "qkv_proj", "q_norm", "k_norm", "out_proj", "comfy_attention"
        )):
            logging.warning("MiniMax H3 Accelerator: skipping reference caching for incompatible block %d.", i)
            return False
    for i in range(1, max(1, patch_blocks - 1)):
        existing = blocks_replace.get(("double_block", i))
        if existing is not None and not isinstance(existing, _RefKVBlockPatch):
            logging.warning(
                "MiniMax H3 Accelerator: %s replaces block %d. Skipping reference caching to keep token counts consistent.",
                type(existing).__name__, i,
            )
            return False

    state = RefKVCacheState(
        cache_mode=cache_mode,
        start_step=start_step,
        refresh_steps=refresh_steps,
        ram_limit_gib=ram_limit_gib,
        end_block=end_block,
        min_ref_tokens=min_ref_tokens,
        verbose=verbose,
    )
    m.model_options["transformer_options"]["h3_ref_kv_cache"] = state
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "h3_ref_kv_cache", _ref_kv_outer_wrapper)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "h3_ref_kv_cache", _ref_kv_diff_wrapper)

    for i in range(patch_blocks):
        previous = blocks_replace.get(("double_block", i))
        m.set_model_patch_replace(_RefKVBlockPatch(i, previous=previous), "dit", "double_block", i)
    return True

