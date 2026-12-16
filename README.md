# MiniMax H3 Accelerator for ComfyUI

Speed up MiniMax H3 videos and image sampling times with one ComfyUI node.

https://github.com/user-attachments/assets/0bb9880e-f1b4-45f7-ba70-20b3e63d150a

[Install](#install) · [Use it](#use-it) · [Comparisons](#comparisons)

- **Residual Forecast** uses earlier steps to predict video and audio updates separately. H3 can skip model calls even with just a text prompt.
- **Reference Cache** reuses calculations for reference images, video and audio. H3 still reads the prompt on every model call.

Use **Reference Cache Only** for large references, especially video clips. It turns off Residual Forecast and keeps every sampling step. A single small photo may save little or no time. Text-only workflows get no benefit.

## Comparisons

Sampling time and speedup over Stock H3 on an RTX 3090 Ti. Each row uses the same inputs and seed, with one timed run per setting after warm-up.

| Comparison | Stock H3 | Balanced | Max Speed | Workflow |
|---|---:|---:|---:|---|
| [Text to video, 20 steps](#text-to-video) | 148.0 s | 81.8 s · 1.81× | 87.8 s · 1.69× | [robot.json](example_workflows/robot.json) |
| [Ref2VA video reference, 20 steps](#video-reference) | 769.9 s | 320.9 s · 2.40× | 239.9 s · 3.21× | [zebra.json](example_workflows/zebra.json) |
| [Speaking portrait, 20 steps](#speaking-portrait) | 76.0 s | 45.4 s · 1.67× | 35.7 s · 2.13× | [train.json](example_workflows/train.json) |
| [FL2VA Turbo LoRA, 8 steps](#turbo-image-to-video) | 98.4 s | 66.4 s · 1.48× | 62.7 s · 1.57× | [drummer.json](example_workflows/drummer.json) |
| [Sequential windows, 20 steps](#sequential-windows) | 378.3 s | 255.4 s · 1.48× | 221.5 s · 1.71× | [kayak.json](example_workflows/kayak.json) |
| [4 MP image edit, 6 steps](#4-mp-image-edit) | 31.9 s | 28.1 s · 1.13× | 24.4 s · 1.31× | [coast.json](example_workflows/coast.json) |

The sequential test uses an earlier Stock H3 run, so its speedups are approximate. [Settings and inputs](benchmarks/README.md) · [Timings and audio scores](benchmarks/comparisons.csv)

All presets can change the picture and sound. Each clip plays three times, once with each render's original stereo audio. The green label marks the active track.

### Text to video

https://github.com/user-attachments/assets/dbb294f7-da97-468c-b12c-7d1eedb79607

> One continuous close tracking shot at tabletop height, following a little red tin wind-up robot from left to right across a sunlit wooden workbench. Its brass key spins as it runs on two short legs. It jumps over a yellow pencil lying across its path, lands on its feet, then bumps into an empty silver tin cup. The cup tips over and rolls away. Keep the whole toy in frame. Real metal, worn red paint, fine wood grain. Audio: fast ticking gears, two quick taps on landing, then a loud metallic clang as the cup falls. No music, speech, titles or cuts.

### Video reference

https://github.com/user-attachments/assets/24a7abb8-4cee-434a-b896-f6d49f30f7fb

> Replace the white horse in &lt;Video 1&gt; with the zebra from &lt;Picture 1&gt; for the entire shot. One real zebra with crisp black and white stripes, an upright striped mane and a dark muzzle canters to the left along the white wall. Keep the zebra's whole body in frame and match the horse's gait, head movements and the sideways camera tracking in &lt;Video 1&gt;. Keep the dirt paddock, wall, farm buildings and daylight unchanged. Audio: natural hoofbeats on soft earth in sync with the strides, quiet wind. No music, speech, captions or cuts.

### Speaking portrait

https://github.com/user-attachments/assets/ae25d822-1e44-4d48-9781-e157117d2001

> From the first frame, the woman from &lt;Picture 1&gt; sits beside a window on a moving train. A continuous chest-up shot in three-quarter profile. Green fields slide past the window behind her. She turns to the camera, looks into the lens, and clearly says in English, "Meet me by the blue door." Her lips move in sync and she gives a small smile as she finishes. Soft daylight, natural skin texture. Audio: one clear female voice over a quiet rhythmic clatter of train wheels. No music, subtitles or cuts.

### Turbo image to video

All three renders use the same eight-step FL2VA Turbo LoRA.

https://github.com/user-attachments/assets/3a78ee32-10b0-4dcd-b574-b1fa7b943f85

> One continuous concert shot of the same drummer in the black shirt at his blue sparkling drum kit. He plays a quick rolling fill across both toms with alternating sticks, then hits the crash cymbal on the right. The brass cymbal wobbles and rings as he grins. The camera pushes in slightly. Warm orange stage lights shine through haze. Audio: a tight succession of live drum hits descending in pitch, one bright cymbal crash, then the natural decay of the cymbal. No backing music, vocals, cuts or text.

### Sequential windows

https://github.com/user-attachments/assets/15d16ba0-acb7-412f-8dbe-36ebd9f445c2

> A smooth side tracking shot following the same paddler in the yellow kayak to the right. A low stone arch bridge comes into view from the right. The kayak glides beneath it, passes through cool shadow, then returns to bright sunlight. The paddler alternates strokes, lifting small drops of water off each blade. Keep the whole yellow kayak in frame as a narrow wake trails behind it. Audio: gentle splashes in time with the paddle, a short echo under the arch, then birdsong. One continuous shot, no cuts, music, speech or text.

### 4 MP image edit

<p align="center">
  <a href="assets/coast.png"><img src="assets/coast.png" width="832" alt="4 MP image edit with Stock H3, Balanced and Max Speed"></a>
</p>

> Turn the coastal road in &lt;Picture 1&gt; into a square travel photograph. Park the yellow and white camper van from &lt;Picture 2&gt; on the grassy shoulder to the left of the road, facing the camera at a slight angle. Place the golden retriever from &lt;Picture 3&gt; sitting in the grass just in front of the passenger-side headlight. Keep the dog's patterned bandana, the van's round headlights, white roof and chrome bumper. Show the full van and both front paws. Keep the sea on the left and the cliffs on the right. Match the cool daylight, shadows under the tires and reflections of the sky in the windshield. No people.

## Install

Use a version of ComfyUI with native H3 support. Install [MiniMax H3 Accelerator](https://registry.comfy.org/nodes/comfyui-minimaxh3-accelerator) through ComfyUI Manager or run this command in your ComfyUI folder. Restart ComfyUI after installation.

```bash
git clone https://github.com/skolastick/ComfyUI-MiniMaxH3-Accelerator.git custom_nodes/ComfyUI-MiniMaxH3-Accelerator
```

## Use it

1. Drag [robot.json](example_workflows/robot.json) into ComfyUI and select your models. This example needs only a prompt.
2. In your own workflow, add **MiniMax H3 Accelerator** after LoRAs and other model patches. Connect its MODEL output to the guider or sampler and any scheduler that uses the model.
3. Start with **Balanced**. Try **Max Speed** for drafts. For large references where you want every step, choose **Reference Cache Only**. Press **Ctrl+B** on the node to compare with Stock H3.

The node uses ComfyUI's attention settings, including PyTorch attention. Reference Cache needs CUDA and Comfy Kitchen. If caching is unavailable, **Reference Cache Only** does nothing. **Balanced** and **Max Speed** can still skip steps.

The reference cache manages system RAM automatically. It used 3.68 GiB for the zebra video and none for text alone. All presets run every step on schedules of six steps or fewer, so bypass the node for six-step text-to-image.
