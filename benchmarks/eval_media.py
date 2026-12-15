"""Media evaluation helpers (PSNR, SSIM, audio cosine, side-by-side contact sheets and crops)."""
from __future__ import annotations

import math
from contextlib import ExitStack
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
import torch.nn.functional as F


def load_video_and_audio(path: str):
    """Return (video_np [T, H, W, 3] uint8, audio_np [C, N] float32 or None, sr)."""
    frames = []
    with av.open(path) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    video = np.stack(frames, axis=0) if frames else np.zeros((0, 1, 1, 3), dtype=np.uint8)
    audio, sr = load_audio(path)
    return video, audio, sr


def load_audio(path: str):
    """Decode channels separately and exclude AAC padding beyond the track duration."""
    with av.open(path) as container:
        if not container.streams.audio:
            return None, None
        stream = container.streams.audio[0]
        sr = stream.rate
        resampler = av.AudioResampler(format="fltp", layout=stream.layout, rate=sr)
        chunks = [chunk.to_ndarray() for frame in container.decode(stream)
                  for chunk in resampler.resample(frame)]
        chunks.extend(chunk.to_ndarray() for chunk in resampler.resample(None))
        audio = np.concatenate(chunks, axis=1) if chunks else None
        if audio is not None and stream.duration is not None and stream.duration > 0:
            samples = round(stream.duration * stream.time_base * sr)
            audio = audio[:, :samples]
    return audio, sr


def load_image(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def check_reference(path: Path, expected_frames: int, fps: int = 24):
    """Catch wrong cuts before running the sampler or labeling the comparisons."""
    with av.open(str(path)) as mux:
        stream = mux.streams.video[0]
        count = stream.frames or sum(1 for _ in mux.decode(stream))
        if stream.average_rate != fps or count != expected_frames:
            raise ValueError(f"{path.name} has {count} frames at {stream.average_rate} fps. "
                             f"Expected {expected_frames} frames at {fps} fps. See the README for the trim command.")


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    mse = float(np.mean((af - bf) ** 2))
    if mse < 1e-10:
        return 99.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def compute_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute mean SSIM over [T, H, W, 3] or [H, W, 3] uint8 arrays."""
    if a.ndim == 3:
        a = a[None]
        b = b[None]
    # Bound temporary CPU tensors while ComfyUI still holds the model in RAM.
    if len(a) > 4:
        batches = ((a[i:i + 4], b[i:i + 4]) for i in range(0, len(a), 4))
        return sum(len(x) * compute_ssim(x, y) for x, y in batches) / len(a)
    ta = torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
    tb = torch.from_numpy(b).permute(0, 3, 1, 2).float() / 255.0
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    k = 11
    pad = k // 2
    mu_a = F.avg_pool2d(ta, k, 1, pad)
    mu_b = F.avg_pool2d(tb, k, 1, pad)
    sig_a = F.avg_pool2d(ta * ta, k, 1, pad) - mu_a * mu_a
    sig_b = F.avg_pool2d(tb * tb, k, 1, pad) - mu_b * mu_b
    sig_ab = F.avg_pool2d(ta * tb, k, 1, pad) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2)
    return float((num / den.clamp(min=1e-8)).mean().item())


def compute_audio_metrics(a: np.ndarray | None, b: np.ndarray | None) -> dict | None:
    if a is None or b is None or a.size == 0 or b.size == 0:
        return None
    n = min(a.shape[-1], b.shape[-1])
    c = min(a.shape[0], b.shape[0])
    # Accumulate the offline cosine metrics in double precision. A long FP32
    # reduction can change the fourth decimal place on quiet audio.
    ta = torch.from_numpy(a[:c, :n].copy()).double()
    tb = torch.from_numpy(b[:c, :n].copy()).double()
    wcos = float(F.cosine_similarity(ta.reshape(1, -1), tb.reshape(1, -1)).item())

    win = torch.hann_window(1024, dtype=ta.dtype)
    sa = torch.stft(ta.mean(0), 1024, hop_length=256, window=win, return_complex=True).abs()
    sb = torch.stft(tb.mean(0), 1024, hop_length=256, window=win, return_complex=True).abs()
    stft_cos = float(F.cosine_similarity(sa.reshape(1, -1), sb.reshape(1, -1)).item())
    log_cos = float(F.cosine_similarity(torch.log1p(sa).reshape(1, -1), torch.log1p(sb).reshape(1, -1)).item())
    return {
        "waveform_cosine": round(wcos, 4),
        "stft_mag_cosine": round(stft_cos, 4),
        "log_stft_cosine": round(log_cos, 4),
    }


def video_metrics(first, second) -> dict:
    """Compare two original renders before scaling, labeling or muxing them together."""
    v0, a0, rate0 = first
    v1, a1, rate1 = second
    if not len(v0) or v0.shape != v1.shape:
        raise ValueError(f"Different or empty video shapes: {v0.shape}, {v1.shape}")
    if a0 is None or a1 is None or a0.shape != a1.shape or a0.shape[0] != 2 or rate0 != rate1:
        raise ValueError("Both runs must produce stereo audio with the same sample rate and length.")
    psnrs = [compute_psnr(a, b) for a, b in zip(v0, v1)]
    return {
        "psnr_mean": round(sum(psnrs) / len(psnrs), 2),
        "psnr_min": round(min(psnrs), 2),
        "ssim": round(compute_ssim(v0, v1), 4),
        "audio": compute_audio_metrics(a0, a1),
        "audio_sample_rate": rate0,
        "frames": len(v0),
    }


def _label(draw, x, y, text, width, size=22, color=(245, 246, 248), align="center"):
    """Fit one line on Windows, Linux or Pillow's built-in font."""
    for pt in range(size, 9, -1):
        for font_name in ("seguisb.ttf", "DejaVuSans-Bold.ttf"):
            try:
                font = ImageFont.truetype(font_name, pt)
                break
            except OSError:
                continue
        else:
            font = ImageFont.load_default(size=pt)
        if draw.textlength(text, font=font) <= width - 16:
            break
    if align == "left":
        draw.text((x, y), text, anchor="lm", font=font, fill=color)
    else:
        draw.text((x + width // 2, y), text, anchor="mm", font=font, fill=color)


def _sheet(width, height, column_width, title, left_label, right_label):
    canvas = Image.new("RGB", (width, height), (20, 22, 27))
    draw = ImageDraw.Draw(canvas)
    _label(draw, 0, 20, title, width, size=21, color=(194, 201, 213))
    _label(draw, 8, 58, left_label, column_width)
    _label(draw, width - column_width - 8, 58, right_label, column_width, color=(141, 238, 199))
    return canvas, draw


def _panel(frame, size, widescreen):
    image = Image.fromarray(frame)
    if widescreen:
        return ImageOps.pad(image, size, Image.Resampling.LANCZOS, color=(18, 20, 25))
    return image.resize(size, Image.Resampling.LANCZOS)


def make_video_comparison_sheet(
    base_v: np.ndarray,
    cand_v: np.ndarray,
    out_path: str,
    title: str,
    indices: list[int] | None = None,
    max_col_width: int = 560,
    left_label: str = "Without Node (Baseline)",
    right_label: str = "With Node (Cached)",
    widescreen: bool = False,
):
    """Build a side-by-side contact sheet (Baseline left, Cached right) across sampled frames."""
    t = min(base_v.shape[0], cand_v.shape[0])
    if indices is None:
        indices = sorted({0, t // 3, (2 * t) // 3, max(0, t - 1)})
    indices = [min(max(0, i), t - 1) for i in indices]

    h, w = base_v.shape[1], base_v.shape[2]
    scale = min(1.0, max_col_width / float(w))
    tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    if widescreen:
        th = round(tw * 9 / 16)

    pad = 8
    header = 84
    canvas, draw = _sheet(tw * 2 + pad * 3, header + len(indices) * (th + pad),
                          tw, title, left_label, right_label)

    for row, idx in enumerate(indices):
        y = header + row * (th + pad)
        im_b = _panel(base_v[idx], (tw, th), widescreen)
        im_c = _panel(cand_v[idx], (tw, th), widescreen)
        canvas.paste(im_b, (pad, y))
        canvas.paste(im_c, (pad * 2 + tw, y))
        draw.rectangle((pad, y, pad + 92, y + 26), fill=(20, 22, 27))
        _label(draw, pad, y + 12, f"Frame {idx}", 92, size=15)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def make_image_comparison_sheet(
    base_img: np.ndarray,
    cand_img: np.ndarray,
    out_path: str,
    title: str,
    max_col_width: int = 768,
    left_label: str = "Without Node (Baseline)",
    right_label: str = "With Node (Cached)",
    *,
    detail_origin: tuple[float, float] = (0.25, 0.25),
):
    """Show the whole image and the same detail from both renders."""
    h, w = base_img.shape[0], base_img.shape[1]
    scale = min(1.0, max_col_width / float(w))
    tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    if not all(0 <= f <= 0.5 for f in detail_origin):
        raise ValueError("The half-size detail must fit inside the source image.")
    x0, y0 = int(w * detail_origin[0]), int(h * detail_origin[1])
    y1 = y0 + h // 2
    x1 = x0 + w // 2
    crop_b = Image.fromarray(base_img[y0:y1, x0:x1]).resize((tw, th), Image.Resampling.LANCZOS)
    crop_c = Image.fromarray(cand_img[y0:y1, x0:x1]).resize((tw, th), Image.Resampling.LANCZOS)
    full_b = Image.fromarray(base_img).resize((tw, th), Image.Resampling.LANCZOS)
    full_c = Image.fromarray(cand_img).resize((tw, th), Image.Resampling.LANCZOS)

    pad = 8
    header = 84
    canvas, _ = _sheet(tw * 2 + pad * 3, header + 2 * (th + pad),
                       tw, f"{title}   |   Full image above, 2x detail below", left_label, right_label)
    canvas.paste(full_b, (pad, header))
    canvas.paste(full_c, (pad * 2 + tw, header))
    canvas.paste(crop_b, (pad, header + th + pad))
    canvas.paste(crop_c, (pad * 2 + tw, header + th + pad))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def extract_first_frame(video_path: str, out_image_path: str) -> str:
    with av.open(video_path) as container:
        for frame in container.decode(video=0):
            img = frame.to_image()
            Path(out_image_path).parent.mkdir(parents=True, exist_ok=True)
            img.save(out_image_path)
            return out_image_path
    raise RuntimeError(f"Could not decode any frame from {video_path}")


def make_side_by_side_video(
    base_v: np.ndarray,
    cand_v: np.ndarray,
    out_path: str,
    left_label: str,
    right_label: str,
    audio_source_path: str | None = None,
    fps: int = 24,
    max_col_width: int = 672,
    crf: int = 18,
    baseline_audio_path: str | None = None,
    widescreen: bool = False,
    audio_labels: tuple[str, str] = ("With Node", "Without Node"),
) -> str:
    """Write side-by-side H.264 with the original cached and optional baseline audio tracks."""
    if not len(base_v) or base_v.shape != cand_v.shape:
        raise ValueError(f"Expected matching, nonempty videos. Got {base_v.shape} and {cand_v.shape}.")
    t = len(base_v)
    h, w = base_v.shape[1], base_v.shape[2]
    scale = min(1.0, max_col_width / float(w))
    tw = max(2, int(round(w * scale)) // 2 * 2)
    th = max(2, int(round(h * scale)) // 2 * 2)
    if widescreen:
        th = 2 * round(tw * 9 / 32)
    header = 56
    gap = 4
    out_w = (tw * 2 + gap) // 2 * 2
    out_h = (th + header) // 2 * 2

    # Pre-render the static top banner once
    banner = Image.new("RGB", (out_w, header), (18, 18, 22))
    draw = ImageDraw.Draw(banner)
    _label(draw, 0, header // 2, left_label, tw, size=26)
    _label(draw, tw + gap, header // 2, right_label, tw, size=26, color=(141, 238, 199))
    banner_np = np.asarray(banner, dtype=np.uint8)

    def frames():
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas[:header, :, :] = banner_np
        for i in range(t):
            canvas[header:, :tw] = _panel(base_v[i], (tw, th), widescreen)
            canvas[header:, tw + gap:] = _panel(cand_v[i], (tw, th), widescreen)
            yield av.VideoFrame.from_ndarray(canvas, format="rgb24")

    sources = [(audio_source_path, audio_labels[0]), (baseline_audio_path, audio_labels[1])]
    return _write_mp4(out_path, frames(), out_w, out_h, fps, crf, sources)


def _write_mp4(out_path, frames, out_w, out_h, fps, crf, audio_sources):
    """Encode the picture once and copy the original stereo tracks in playback order."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        out_container = stack.enter_context(av.open(out_path, mode="w", options={"movflags": "+faststart"}))
        vstream = out_container.add_stream("libx264", rate=fps)
        vstream.width = out_w
        vstream.height = out_h
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"crf": str(crf), "preset": "medium"}

        tracks = []
        for path, name in audio_sources:
            if not path:
                continue
            source = stack.enter_context(av.open(path))
            if not source.streams.audio:
                raise ValueError(f"Missing audio in {path}")
            src = source.streams.audio[0]
            dst = out_container.add_stream_from_template(src, opaque=True)
            dst.metadata["handler_name"] = name
            dst.disposition = 0 if tracks else av.stream.Disposition.default
            tracks.append((source, src, dst))

        for frame in frames:
            for pkt in vstream.encode(frame):
                out_container.mux(pkt)
        for pkt in vstream.encode():
            out_container.mux(pkt)

        # Preserve AAC packets, timestamps and encoder delay. A second lossy encode
        # would alter the very audio being compared.
        for source, src, dst in tracks:
            for packet in source.demux(src):
                if packet.dts is not None:
                    packet.stream = dst
                    out_container.mux(packet)

    return out_path


def make_ref2va_grid(rows, original_video, portrait, out_path, title, steps, fps=24, crf=18, poster_path=None):
    """Show the two reference inputs and three same-seed renders on a square canvas."""
    names = ("baseline", "balanced", "max_speed")
    paths = [rows[name]["media_path"] for name in names]
    cell = (504, 288)
    accent = (141, 238, 199)
    muted = (184, 195, 209)
    template = Image.new("RGB", (1080, 1080), (18, 20, 25))
    draw = ImageDraw.Draw(template)
    _label(draw, 24, 42, title, 760, size=43, align="left")
    _label(draw, 25, 96, f"{steps} steps   /   1344 × 768   /   {fps} fps   /   Sampling time",
           750, size=26, color=muted, align="left")
    with Image.open(portrait) as image:
        wide = image.width > image.height
        picture = ImageOps.contain(image.convert("RGB"), (156 if wide else 88, 110), Image.Resampling.LANCZOS)
        _label(draw, 710 if wide else 770, 69, "Portrait input", 181 if wide else 191, size=25, color=muted)
        template.paste(picture, (1056 - picture.width, 69 - picture.height // 2))
    for y in (138, 560, 984):
        draw.line((24, y, 1055, y), fill=(61, 66, 75), width=2)
    _label(draw, 24, 171, "Original video", cell[0], size=33)
    for name, label, x, top in (("baseline", "Without node", 552, 198),
                                 ("balanced", "balanced", 24, 620),
                                 ("max_speed", "max_speed", 552, 620)):
        row = rows[name]
        color = (245, 246, 248) if name == "baseline" else accent
        _label(draw, x, top - 27, label, cell[0], size=33, color=color)
        ratio = rows["baseline"]["sampling_s"] / row["sampling_s"]
        _label(draw, x, top + 322, f"{row['sampling_s']:.1f} s    /    {ratio:.2f}×", cell[0], size=33)
    _label(draw, 24, 1024, "Audio plays from balanced by default", 1032, size=26, color=muted)

    def fit(frame):
        return ImageOps.pad(frame.to_image(), cell, method=Image.Resampling.LANCZOS, color=(9, 10, 12))

    def frames():
        with ExitStack() as stack:
            inputs = [stack.enter_context(av.open(str(path))) for path in [original_video, *paths]]
            if any(c.streams.video[0].average_rate != fps for c in inputs):
                raise ValueError(f"Expected {fps} fps on all four inputs.")
            reference = [fit(f) for f in inputs[0].decode(video=0)]
            if not reference:
                raise ValueError("Empty reference video.")
            outputs = [c.decode(video=0) for c in inputs[1:]]
            count = 0
            for i, batch in enumerate(zip(*outputs, strict=True)):
                count += 1
                canvas = template.copy()
                canvas.paste(reference[i % len(reference)], (24, 198))
                if len(reference) == inputs[1].streams.video[0].frames:
                    note = f"{len(reference)} frames    /    {len(reference) / fps:g} s"
                else:
                    action = "Replaying" if i >= len(reference) else "Loops after"
                    note = f"{action} {len(reference) / fps:g} s"
                _label(ImageDraw.Draw(canvas), 24, 520, note,
                       cell[0], size=30, color=muted)
                for frame, position in zip(batch, ((552, 198), (24, 620), (552, 620))):
                    canvas.paste(fit(frame), position)
                if poster_path is not None and i == inputs[1].streams.video[0].frames // 2:
                    canvas.save(poster_path)
                yield av.VideoFrame.from_image(canvas)
            if not count:
                raise ValueError("Empty rendered video.")

    tracks = [(paths[1], "balanced"), (paths[0], "Without Node"), (paths[2], "max_speed")]
    return _write_mp4(str(out_path), frames(), 1080, 1080, fps, crf, tracks)


def make_three_way_comparison(
    rows, out_path, title, frame_count, source_size, fps=24, crf=18, *, steps=20,
    order=("baseline", "balanced", "max_speed"), labels=None, poster_path=None,
):
    """Stack wide shots vertically and line up portraits horizontally. Keep every frame in sync."""
    paths = [rows[name]["media_path"] for name in order]
    wide = source_size[0] > source_size[1]
    if len(order) != 3 or len(set(order)) != 3:
        raise ValueError("The comparison needs three different render keys.")
    if labels is not None and (len(labels) != 3 or not wide):
        raise ValueError("Custom labels require three widescreen clips.")
    cell = (928, 522) if wide else (512, 640)
    positions = [(22, y) for y in (54, 630, 1206)] if wide else [(x, 156) for x in (16, 544, 1072)]
    template = Image.new("RGB", (972, 1728) if wide else (1600, 856), (18, 20, 25))
    draw = ImageDraw.Draw(template)
    muted = (190, 201, 214)
    if not wide:
        _label(draw, 16, 29, f"{title}     /     {source_size[0]} × {source_size[1]}     /     "
               f"{frame_count} frames at {fps} fps     /     {steps} steps", 1568, size=30, color=muted)
        draw.line((16, 59, 1583, 59), fill=(61, 66, 75), width=2)
        _label(draw, 16, 825, "Sampling time     /     Audio plays from balanced by default",
               1568, size=26, color=muted)
    for i, ((x, y), name) in enumerate(zip(positions, order)):
        label = "Without node" if name == "baseline" else name
        color = (245, 246, 248) if name == "baseline" else (141, 238, 199)
        seconds = rows[name]["sampling_s"]
        if labels is not None:
            _label(draw, x, y - 27, labels[i], 534, size=34, color=(245, 246, 248), align="left")
            _label(draw, x + 544, y - 27, f"{seconds:.1f} s sampling", 384, size=32, color=muted)
            continue
        ratio = rows["baseline"]["sampling_s"] / seconds
        if wide:
            _label(draw, x, y - 27, label, 356, size=36, color=color, align="left")
            _label(draw, x + 368, y - 27, f"{seconds:.1f} s sampling    /    {ratio:.2f}×", 560, size=33)
        else:
            _label(draw, x, 87, label, cell[0], size=37, color=color)
            _label(draw, x, 129, f"{seconds:.1f} s    /    {ratio:.2f}×", cell[0], size=32)

    if labels is None:
        tracks = [(rows[k]["media_path"], label) for k, label in
                  (("balanced", "balanced"), ("baseline", "Without Node"), ("max_speed", "max_speed"))]
    else:
        tracks = list(zip(paths, labels))
    frames = _comparison_frames(paths, template, positions, source_size, frame_count, fps,
                                cell=cell, poster_path=poster_path, poster_frame=frame_count // 2)
    return _write_mp4(str(out_path), frames, *template.size, fps, crf, tracks)


def make_four_way_comparison(
    rows, out_path, frame_count, source_size, *, order, labels, poster_path=None, fps=24, crf=18,
):
    """Show four renders at native size, with the control in the top left and its audio first."""
    if len(order) != 4 or len(set(order)) != 4 or len(labels) != 4:
        raise ValueError("The grid needs four different render keys and four labels.")
    width, height = source_size
    template = Image.new("RGB", (2 * width + 64, 2 * height + 176), (18, 20, 25))
    draw = ImageDraw.Draw(template)
    positions = [(x, y) for y in (72, 152 + height) for x in (24, 40 + width)]
    base = rows[order[0]]["sampling_s"]
    for (x, y), name, label in zip(positions, order, labels):
        seconds = rows[name]["sampling_s"]
        _label(draw, x, y - 35, label, width * 3 // 5, size=38, align="left")
        timing = f"{seconds:.1f} s    /    {base / seconds:.2f}×"
        _label(draw, x + width * 3 // 5, y - 35, timing, width * 2 // 5, size=36,
               color=(190, 201, 214) if name == order[0] else (141, 238, 199))
    paths = [rows[k]["media_path"] for k in order]
    frames = _comparison_frames(paths, template, positions, source_size, frame_count, fps,
                                poster_path=poster_path, poster_frame=min(fps // 2, frame_count // 2))
    return _write_mp4(str(out_path), frames, *template.size, fps, crf, zip(paths, labels))


def _comparison_frames(paths, template, positions, source_size, frame_count, fps, *,
                       poster_path, poster_frame, cell=None):
    """Decode the original renders in lockstep. Only resize if a layout requests it."""
    with ExitStack() as stack:
        inputs = [stack.enter_context(av.open(str(path))) for path in paths]
        for source in inputs:
            v = source.streams.video[0]
            if (v.width, v.height, v.average_rate) != (*source_size, fps):
                raise ValueError(f"Expected {source_size} at {fps} fps for each render.")
        count = 0
        for batch in zip(*(source.decode(video=0) for source in inputs), strict=True):
            canvas = template.copy()
            for pos, frame in zip(positions, batch, strict=True):
                picture = frame.to_image() if cell is None else _panel(
                    frame.to_ndarray(format="rgb24"), cell, source_size[0] > source_size[1],
                )
                canvas.paste(picture, pos)
            if poster_path is not None and count == poster_frame:
                canvas.save(poster_path)
            yield av.VideoFrame.from_image(canvas)
            count += 1
        if count != frame_count:
            raise ValueError(f"Expected {frame_count} frames, decoded {count}.")
