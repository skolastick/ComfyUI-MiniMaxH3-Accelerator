# Comparison settings

[Back to the node](../README.md) · [Measurements](comparisons.csv)

Each workflow starts on **Balanced**. Select MiniMax H3 Accelerator and press **Ctrl+B** for Stock H3. Press **Ctrl+B** again and select **Max Speed** for the third run. Keep seed `424242`. Download the linked photos and video and select them in the load nodes.

Each setting had one timed run after a one-step warm-up at seed `424243`. Timings exclude text encoding, decoding and saving. Speedups and percentages use the unrounded times. The benchmark used detailed logging. The release keeps the same sampling settings and prints a summary.

The comparison videos play at 24 fps. Each pass uses the original 32 kHz stereo AAC audio from one render, with no change in volume.

The CSV compares each original render with Stock H3. PSNR and SSIM measure image similarity. STFT magnitude cosine compares the frequency content of the two channels mixed to mono. Waveform cosine compares the stereo samples directly. A different performance can score lower even when the audio is clear.

## Preset behavior

Balanced and Max Speed can skip model calls on schedules longer than six steps. On schedules over 12 steps, Balanced allows up to two skips in a row and Max Speed allows three.

Reference Cache Only leaves Residual Forecast off. It uses the same cache settings as Balanced, including a halfway refresh on schedules of at least six steps. Max Speed skips that refresh. The published comparisons cover Stock H3, Balanced and Max Speed.

Reference caching starts at 448 reference tokens. A single first frame at 864 × 480 supplies 405 tokens, so the node leaves it uncached. At 1344 × 768 the same frame supplies 1,008 tokens.

The cutoff determines when caching starts. It doesn't guarantee a speedup. In a separate 20-step run of the speaking portrait, the photo accounted for 494 of 12,352 tokens. Stock H3 took 84.37 s and Reference Cache Only took 82.81 s in the same session. Larger references give H3 more work to reuse.

The cache uses 4 bits for visual references, with INT8 as a fallback. Reference audio uses INT8. The cache and its transfer buffers share a 16 GiB system RAM limit. When sizing them, the node aims to leave 4 GiB free. It caches fewer blocks or skips caching if space runs low.

Reference Cache keeps every target audio token live. On skipped steps, Residual Forecast predicts H3’s 32-channel audio latent separately in FP32. H3 decodes it to stereo.

## Command line

With ComfyUI running, use `python benchmarks/run_benchmarks.py --case robot --server 127.0.0.1:8899` from the repo root. Change the port to match your server. Use `--case all` for all six workflows. The runner uses the model and input filenames in the workflows. ComfyUI saves the renders. Timings go in `benchmarks/out/`.

## Setup

- RTX 3090 Ti, 24 GB, PCIe 4.0 ×16, 450 W limit, 64 GB system RAM
- ComfyUI 0.48.0, commit `ffd7923c5`, Comfy Kitchen 0.2.43, PyTorch 2.13.0+cu130, NVIDIA driver 616.92
- Comfy Kitchen attention (`--use-ck-attention`), dynamic VRAM, 2 GB of VRAM headroom, simple scheduler

The node follows ComfyUI's attention selection. These timings cover Comfy Kitchen attention only. PyTorch attention also works. Reference Cache uses Comfy Kitchen functions for quantization and rotary embeddings regardless of the attention backend.

<details>
<summary>Model filenames</summary>

- `minimaxH3INT8INT4_fl2vaINT8Pruned.safetensors`
- `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
- `minimax_h3_video_vae_fp16.safetensors`
- `minimax_h3_audio_vae_fp32.safetensors`
- `minimaxH3INT8INT4_ref2vaINT8Pruned.safetensors`
- `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`
- `minimax_h3_image_pruned_int8_convrot.safetensors`
- `minimax_h3_image_vae_fp16.safetensors`

</details>

## Text to video

[robot.json](../example_workflows/robot.json) · [Comparison](../README.md#text-to-video) · 928 × 512 · 141 frames · 20 steps · `res_multistep`

Use the FL2VA checkpoint with both frame inputs disconnected.

> One continuous close tracking shot at tabletop height, following a little red tin wind-up robot from left to right across a sunlit wooden workbench. Its brass key spins as it runs on two short legs. It jumps over a yellow pencil lying across its path, lands on its feet, then bumps into an empty silver tin cup. The cup tips over and rolls away. Keep the whole toy in frame. Real metal, worn red paint, fine wood grain. Audio: fast ticking gears, two quick taps on landing, then a loud metallic clang as the cup falls. No music, speech, titles or cuts.

## Video reference

[zebra.json](../example_workflows/zebra.json) · [Comparison](../README.md#video-reference) · 1344 × 768 · 90 frames · 20 steps · `euler`

Load [Daniel Mainye's 1800 × 1200 zebra photo](https://unsplash.com/photos/a-zebra-stands-in-dry-grass-in-a-savanna-VK3KtCyziJg) as Picture 1 and [Alparslan Uzun's horse](https://www.pexels.com/video/a-horse-running-in-a-field-near-a-wall-20084214/) as Video 1. Start at 1.5 s, mirror the clip horizontally, remove the audio and take 90 frames at 24 fps.

> Replace the white horse in &lt;Video 1&gt; with the zebra from &lt;Picture 1&gt; for the entire shot. One real zebra with crisp black and white stripes, an upright striped mane and a dark muzzle canters to the left along the white wall. Keep the zebra's whole body in frame and match the horse's gait, head movements and the sideways camera tracking in &lt;Video 1&gt;. Keep the dirt paddock, wall, farm buildings and daylight unchanged. Audio: natural hoofbeats on soft earth in sync with the strides, quiet wind. No music, speech, captions or cuts.

## Speaking portrait

[train.json](../example_workflows/train.json) · [Comparison](../README.md#speaking-portrait) · 640 × 800 · 73 frames · 20 steps · `euler`

Load [Felicia Varzari's portrait](https://unsplash.com/photos/young-woman-with-short-brown-hair-backlit-by-sun-Phz4l-BWJnY) as Picture 1. Leave the video input empty.

> From the first frame, the woman from &lt;Picture 1&gt; sits beside a window on a moving train. A continuous chest-up shot in three-quarter profile. Green fields slide past the window behind her. She turns to the camera, looks into the lens, and clearly says in English, "Meet me by the blue door." Her lips move in sync and she gives a small smile as she finishes. Soft daylight, natural skin texture. Audio: one clear female voice over a quiet rhythmic clatter of train wheels. No music, subtitles or cuts.

## Turbo image to video

[drummer.json](../example_workflows/drummer.json) · [Comparison](../README.md#turbo-image-to-video) · 896 × 1120 · 90 frames · 8 steps · `euler`

Use [Yan Krukau's drummer](https://www.pexels.com/photo/a-man-holding-a-drumstick-playing-the-drums-9010101/) as the first frame. Keep the eight-step FL2VA Turbo LoRA at strength 1.0 for all three runs, including Stock H3.

> One continuous concert shot of the same drummer in the black shirt at his blue sparkling drum kit. He plays a quick rolling fill across both toms with alternating sticks, then hits the crash cymbal on the right. The brass cymbal wobbles and rings as he grins. The camera pushes in slightly. Warm orange stage lights shine through haze. Audio: a tight succession of live drum hits descending in pitch, one bright cymbal crash, then the natural decay of the cymbal. No backing music, vocals, cuts or text.

## Sequential windows

[kayak.json](../example_workflows/kayak.json) · [Comparison](../README.md#sequential-windows) · 1344 × 768 · 107 frames · 20 steps · `res_multistep`

Use [Jeffrey Eisen's kayak](https://www.pexels.com/photo/man-using-yellow-kayak-on-the-river-9172871/) as the first frame. The three windows use `context_length=56`, `context_overlap=22`, `carry_frames=22` and `sequential_steps=10`. H3 runs the first 10 steps per window, then the last 10 across all three.

Balanced and Max Speed run H3 at step 10 in each window so the next window gets freshly computed audio and video in the overlap. Stock H3 ran in an earlier session. Other GPU activity may have affected the preset timings.

> A smooth side tracking shot following the same paddler in the yellow kayak to the right. A low stone arch bridge comes into view from the right. The kayak glides beneath it, passes through cool shadow, then returns to bright sunlight. The paddler alternates strokes, lifting small drops of water off each blade. Keep the whole yellow kayak in frame as a narrow wake trails behind it. Audio: gentle splashes in time with the paddle, a short echo under the arch, then birdsong. One continuous shot, no cuts, music, speech or text.

## 4 MP image edit

[coast.json](../example_workflows/coast.json) · [Comparison](../README.md#4-mp-image-edit) · 2048 × 2048 · 6 steps · `euler`

Load [Karen Cann's road](https://unsplash.com/photos/a-coastal-road-runs-alongside-the-ocean-with-grassy-cliffs-FGoqVZSqeSk), [Nick Baker's camper](https://unsplash.com/photos/yellow-volkswagen-t2-van-on-concrete-road-VuPIUePS_vU) and [Samantha Fortney's dog](https://unsplash.com/photos/a-golden-retriever-dog-wearing-a-bandana-and-looking-at-the-camera-yTEgmxui2KI) in that order. Balanced and Max Speed ran all six steps. The bottom row shows crops at the original resolution.

> Turn the coastal road in &lt;Picture 1&gt; into a square travel photograph. Park the yellow and white camper van from &lt;Picture 2&gt; on the grassy shoulder to the left of the road, facing the camera at a slight angle. Place the golden retriever from &lt;Picture 3&gt; sitting in the grass just in front of the passenger-side headlight. Keep the dog's patterned bandana, the van's round headlights, white roof and chrome bumper. Show the full van and both front paws. Keep the sea on the left and the cliffs on the right. Match the cool daylight, shadows under the tires and reflections of the sky in the windshield. No people.

[Unsplash license](https://unsplash.com/license) · [Pexels license](https://www.pexels.com/license/)
