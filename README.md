<div align="center">

<img src="https://github.com/user-attachments/assets/fb602a3c-4a2a-48da-8c44-d36417f4633b" height="120">
<h1>ComfyUI-Easy-Media</h1>

[中文文档](./README_CN.md) | [Changelog](./CHANGELOG.md)

A ComfyUI custom node package for streamlined media loading and video pipeline assembly. Provides intuitive nodes that simplify media resource editing and loading with user-friendly parameters, making it easier to build and configure video processing workflows.

[![][github-release-shield]][github-release-link]
[![][github-stars-shield]][github-stars-link]
[![][github-forks-shield]][github-forks-link]
[![][github-license-shield]][github-license-link]
[![][workflow-shield]][workflow-link]

<img src="https://github.com/user-attachments/assets/cb2ff081-cb73-4d26-87f0-49380c4d6360" style="width:100%">
</div>

## 📦 Installation

> [!IMPORTANT]
> It is strongly recommended that before installing this node package, you first ensure that `FFmpeg` has already been installed in your system environment

```bash
cd Your_ComfyUI_Path/custom_nodes
git clone https://github.com/yolain/ComfyUI-Easy-Media.git
```

## ✏️ Example Workflows

After installing, open ComfyUI and find the bundled example workflows in the **Templates** panel on the left sidebar — look for entries under **ComfyUI-Easy-Media**.

<a id="multitrack-workflow-skill"></a>

### 🤖 Generate MultiTrack Workflows with a Skill

The package includes the `easy-media-multitrack-workflow` Skill. Give Codex your assets and requirements in natural language to create a workflow from the bundled template or modify an existing one, automatically configuring the timeline, prompts, continuity modes, and sampling settings.

```text
Use $easy-media-multitrack-workflow to create three 5-second tasks from these reference images and prompts.
Use Shot for the first segment and Context for the next two, then generate a new workflow JSON.
```

By default, the Skill only generates JSON. When explicitly asked to run the workflow, it can upload assets and submit it to ComfyUI. See the [Skill documentation](./skills/easy-media-multitrack-workflow/README.md) for installation and detailed usage.

## ✨ Features

<a id="face-beauty"></a>

### 🪄 (New) Face Beauty

![faceBeautify](https://github.com/user-attachments/assets/fd448328-b604-4b61-9fb0-afe50f86c62a)

Portrait reshaping, skin retouching and makeup adjustments in `EasyUse/Image`, with controls for the face, proportions, eyes, nose, brows and mouth.

- **`easy faceBeautify`**: select a portrait or connect an IMAGE, adjust sliders with live preview, and compare before/after results.
- **`easy faceBeautifyStatic`**: native numeric controls with hexadecimal lip/blush colors. Connect its IMAGE output to a preview or save node to execute it.

Both output the processed IMAGE and `preset_json`. Connect this JSON to the static node's optional `preset` input to reuse adjustments on another image.

Install the optional dependency in ComfyUI's Python environment and restart ComfyUI; the Face Landmarker model downloads automatically on first use:

```bash
python -m pip install 'mediapipe>=0.10.20,<0.11'
```

One face per image; no detected face leaves the image unchanged. IMAGE batches process every frame at the input resolution, while the editor previews the first. Video processing has no temporal stabilization.

### 🎞️ MultiTrack Project Pipeline

![pipeline](https://github.com/user-attachments/assets/0170ae6f-149e-41ba-9bdf-03ec31b0625e)

Introduced in v1.3.0, the MultiTrack Project Pipeline connects timeline arrangement, segment generation, context continuity, and final video assembly. **MultiTrack Project currently supports MiniMax H3**; MultiTrack Editor remains independent of any model and can still feed other model workflows.

Use the [workflow generation Skill](#multitrack-workflow-skill) to configure this pipeline through natural language, either from a blank template or by modifying an existing workflow.

```text
MultiTrack Editor ── TRACKS_INFO ──→ MultiTrack Project ── PROJECT_NAME ──→ MultiTrack Project Video Combine ── VIDEO ──→ SaveVideo
                                          ↑
                                    model_loader
                              (optional model_loader_2nd)
```

> [!IMPORTANT]
> **v1.3.0 loads media on demand.** When a timeline has no Slot references, the editor no longer loads all images, audio, and video in advance. Its `IMAGES`, `AUDIO`, and `VIDEO` outputs are `None` by design. The project pipeline only needs `TRACKS_INFO`; older workflows that consume media directly should use [MultiTrack Task Output](#multitrack-lazy-loading).

#### 1. MultiTrack Editor: Tasks and Continuity

Select the `MiniMax` format, set the target dimensions and frame rate, enter prompts for each task segment, and add reference images, video, or audio as needed. See the [MultiTrack Editor overview](#multitrack-editor) below for tracks, task modes, and media editing.

The new **continuity mode** determines how a task follows the previous segment. It is configured separately from task modes such as text-to-video, image-to-video, and reference-to-video:

| Continuity Mode | Generation Behavior | Use Cases |
|-----------------|---------------------|-----------|
| **Shot (`shot`)** | Generates independently, without inheriting motion or audio context from the previous segment | New shots, scene changes, and deliberate cuts |
| **Context (`context`)** | Uses the tail of the previous result's audio/video latent to continue motion and sound | Continuous action, long takes, and ongoing audio |
| **Drift Control Context (`context_drift`)** | In the first pass, applies Drift-Control to the copied video prefix: a denoise mask recalculated for each sampling step allows more change away from the seam and tapers to a fixed boundary. This limits visual drift while carrying motion forward; audio transitions softly. The second pass uses the standard high-resolution anchor without Drift-Control. | Change a subject or appearance while retaining the previous motion |
| **Context Window (`context_window`)** | Generates and saves the starting segment and its window subsegments as one batch, using each task's own prompt and references | Continue a shot across several prompts in a MiniMax H3 MultiTrack Project |

The first segment starts in Shot mode. Set subsequent segments individually or select multiple tasks to change them together. For example, “Shot → Context → Context → Shot” creates three connected segments followed by a new shot. This setting affects **generation**, rather than adding a crossfade during assembly. Context does not guarantee seamless continuity across arbitrary scene or prompt changes.

To create a Context Window group, select consecutive tasks and choose **Context Window**. The first selected task starts the group, and all selected tasks except the last must have the same duration. The editor labels a group as `1`, `1-2`, `1-3`, and the project runs it as segment `1`. If you split a saved group and queue a later segment, the project tells you which segment to regenerate from. Context Window supports Single and Dual sampling and requires a ComfyUI build with `MiniMaxH3ContextWindows`.

The controls below the prompt apply to the entire window group. **Motion continuation** defaults to 70% of the active sampling steps. Set it to 0% to sample the overlapping windows jointly from the start. **Context overlap** defaults to 39 frames and follows H3's 5, 22, 39, 56… frame grid. ComfyUI limits the effective overlap for short windows.

#### 2. MultiTrack Project: Encoding, Sampling, and Segment Loops

Connect the editor's `TRACKS_INFO` to `tracks_info`, then connect a `model_loader` containing the H3 model, CLIP, video VAE, and audio VAE. The node automatically expands the tasks in sequence, so no manual segment-index loop is needed:

```text
Read task and load media on demand → Encode prompts and reference conditioning → First pass
    → [Optional: upscale video latent → Second pass] → Decode audio/video → Trim context overlap
    → Save segment and context → Process next task → Output project name
```

Each task uses its own prompts, references, and continuity mode. With Context enabled, the first pass uses the previous segment's context at the corresponding resolution and the second pass uses its final high-resolution result to preserve the join. The project saves each generated segment or window group before moving on. You can choose a starting segment and count, or save a first-pass preview and resume the second pass later. See [MultiTrack Project details](#multitrack-project) for settings, upscaler dependencies, and the context implementation's source and adaptations.

#### 3. MultiTrack Project Video Combine: Preview, Select, and Export

Connect `PROJECT_NAME` to the combine node to preview saved segments, choose a version for each, and assemble the final video. **Auto combine** produces a complete video in one workflow run. Turn it off to review results first, then click **Combine** to run only assembly and downstream saving without re-running the model. If a segment has multiple generated versions, select two for synchronized comparison before choosing the final version. See [MultiTrack Project Video Combine](#multitrack-project-video-combine) for details.

<a id="multitrack-editor"></a>

### 🎞️ MultiTrack Editor


> **Tips:** The advantage of the multi-track editor is its decoupling design — it is used solely for media editing and loading, and is not bound to any model. Users can freely choose any model node to process the media data output by the multi-track editor.

`easy multiImagesLoader` provides the same resolution choices for an ordered list of up to 25 images. Add images through the media selector or drop image files onto the grid; the node resizes each image and outputs an IMAGE list in grid order.

#### Overview

![multiTrackEditor](https://github.com/user-attachments/assets/45dc72fd-d2bc-4df9-9e46-5c3e7fc6aa62)

#### Tracks

| Track Type | Description |
| - | - |
| Task Track | Supports multiple task type definitions such as t2v, i2v, r2v, v2v |
| Video Track | Import and manage video clips, supporting multi-segment video stitching and intelligent segmentation |
| Audio Track | Import and manage audio clips, supporting multi-segment audio stitching |
| Subtitle Track | Add subtitles recognized from audio/video |

- Task segments are the core of this node; workflows can be designed for automatic looping based on the number of task track segments
- When adding video clips to the video track, corresponding task segments will be automatically added with matching duration
- Selecting a task segment allows you to set image, task type, and user prompt / system prompt (defaults exist based on task type, or you can write your own)
- The MultiTrack Info Output node outputs video dimensions, total frame count, frame rate, and task count
- The MultiTrack Task Output node outputs user prompt & system prompt for corresponding segments; users can decide whether to connect LLM nodes for prompt expansion or use images in segments for reverse inference

#### MiniMax H3 RefMods

Install `ComfyUI-MiniMaxH3Mod` and place your `.safetensors` RefMods in `ComfyUI/models/refmods/`. Use **Add Mod** to add up to eight RefMods per task segment, with a separate limit for reference images. Put a thumbnail with the same base filename next to the model and use `@` in the user prompt to select the mod.

MultiTrack Project applies RefMods automatically. For custom workflows, connect the `mods` output of MultiTrack Task Output to `MiniMaxH3RefModApply`. The **Media to H3 RefMod Refs** and **Save H3 RefMods** nodes help prepare media for RefMod creation and save mods with optional thumbnails.

<a id="multitrack-lazy-loading"></a>

#### v1.3.0 Lazy Media Loading and Workflow Migration

The editor passes time ranges, prompts, media locations, and track settings through `TRACKS_INFO`. Downstream output nodes load the required media when processing each task, reducing the cost of decoding and assembling an entire long timeline in advance. Metadata probing, frontend thumbnails, and waveform previews are separate from loading complete media for workflow execution.

| Timeline Sources | Editor Outputs | How to Access Media |
|------------------|----------------|---------------------|
| Files or URLs, **without Slot references** | `TRACKS_INFO` is available; media outputs are `None` | Connect `TRACKS_INFO` to MultiTrack Project or MultiTrack Task Output for loading on demand |
| **Slot references** to upstream image, audio, or video inputs | Retains immediate loading and media outputs; requests only the input types actually referenced | Continue using the editor's media outputs and companion output nodes |

If an older workflow connects directly to the editor's media outputs, insert `MultiTrack Task Output (easy multiTrackTaskOutput)`:

- **Process one segment at a time:** Connect `TRACKS_INFO` and set `task_index = 0, 1, 2…` to retrieve media for the corresponding task range.
- **Retrieve all media at once:** Set `task_index = -1` to output the entire timeline's media, replacing the editor's former full-media output behavior. This restores the resource cost of loading the full timeline.
- **Read only dimensions, frame rate, total frames, and task count:** Use `MultiTrack Info Output`; complete media loading is unnecessary for this metadata.
- **Use the project pipeline:** MultiTrack Project calls Task Output internally, so no extra Task Output node is needed between the editor and the project.

#### v1.3.x Task and Audio Settings

- **Task track** supports Shot, Context, Drift Control Context, and Context Window. Select multiple task segments to change their task mode, continuity mode, and reference image size together.
- **Lock audio:** In MultiTrack Project, the input audio constrains visual generation, and the delivered video uses the original task audio instead of regenerating it. This differs from using audio only as a reference.
- **Reuse audio:** Share the same reference audio across tasks without copying it under every segment. Up to 15 seconds are used, without truncating it to a shorter task duration.

#### Use Cases

| Scenario | Description | Requirements |
|----------|-------------|-------------|
| Video Generation | MiniMax H3/wan/bernini/ltx t2v, i2v, r2v | Task track segments only |
| Video Editing | bernini v2v, bernini vi2v, wan animate, ltx video replace, ltx iclora edit/inpaint/outpaint | Video track segments + task track segments |
| Video Reference | wan scail2, wan animate, ltx iclora guide | Video track segments + task track segments |
| Video Dubbing | wan infinititalk, longcat avatar, ltx ai2v | Task track segments + audio track segments |
| Video Subtitles | - | Task track segments + subtitle track segments |

- Only the most common open-source model generation types are listed; theoretically any video model pipeline can use the multi-track editor as a preprocessing tool

#### Optional Models

| Scenario | Description | Download | Local Path | Prerequisites 
| - | - | - | - | - | 
| **Video Subtitles (Whisper)** | Audio/video recognition to generate subtitles | [Whisper Large V3](https://huggingface.co/Comfy-Org/HuMo_ComfyUI/tree/main/split_files/audio_encoders) | models/audio_encoders/ | `pip install openai-whisper` |
| **Video Subtitles (Qwen3)** | Audio/video recognition to generate subtitles | [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) <br> [Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) | models/Qwen3-ASR/ | `pip install qwen-asr torchaudio` |
| **Subtitle Narration** | Convert subtitles to speech voiceover | [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | models/voxcpm/ | `pip install voxcpm` |
| **Shot Detection** | Intelligently segment video shots | [OmniShotCut](https://huggingface.co/uva-cv-lab/OmniShotCut/resolve/main/OmniShotCut_ckpt.pth) | models/checkpoints | - |

> **Note:** Some models support automatic download via the built-in Easy-Media model download interface. Model files will be placed in the `ComfyUI/models/` directory.

### Local OpenAI-compatible Prompt Enhancement

`easy multiTrackPromptEnhancer` and `easy multitrackPromptEnhanceToProject` support **openai_compatible (local)** through `/v1/chat/completions`, including [Strata](https://github.com/Niko1221/Strata). The seven options are `base_url`, `model_name`, `apikey`, `max_tokens`, `temperature`, `reasoning_effort`, and `force_unload`.

`base_url` is empty by default: a nonempty node value takes priority, followed by `OPENAI_LOCAL_BASE_URL` in `config.yaml` and finally `http://127.0.0.1:8080/v1`. Server roots, `/v1` bases, full Chat Completions URLs, and proxy prefixes are accepted. `model_name` is also empty by default: the node value overrides `OPENAI_LOCAL_MODEL_NAME`; otherwise `/v1/models` must identify one model (aliases for that same model are accepted). If discovery is unavailable or multiple distinct models are listed, fill `model_name` explicitly. API keys are optional and read from `OPENAI_LOCAL_API_KEY` in config.yaml or the environment.

`max_tokens` defaults to empty and is omitted from the request, leaving the output limit to the service. Positive integers and STRING/INT connections are supported. Output includes thinking and must fit beside the input in the server's context. An explicit output limit rejected with Strata's positive remaining-output allowance is reduced to that allowance and retried once without truncating input. Other errors and inputs with no output space still fail. Existing workflows keep saved field values; select the new provider and clear saved limits or addresses to use the defaults.

`reasoning_effort` defaults to `high`; `none`, `low`, `medium`, and `high` are sent directly, without `enable_thinking` or `chat_template_kwargs`. The service must support the selected effort; Strata's `none` disables thinking. Only final answer text is returned: separate reasoning fields, thinking content blocks, and inline `<think>` blocks are excluded. Reasoning-only responses fail. Temperature defaults to 0.7, timeout is 600 seconds, and other settings follow the service defaults. Vision-capable models receive images; each video is sampled into up to 24 image frames. Audio is omitted.

Both nodes offload ComfyUI's loaded models and clear allocator caches before local inference; cleanup failures stop the request. `force_unload` defaults to **false**. When enabled, it separately calls `/v1/unload?wait=1` after inference, including failures. Enable it for Strata or services that implement that endpoint; keep it disabled otherwise. Unload errors are reported. The generated Chat Completions payload does not contain `force_unload`. Strata runs on the machine selected by `base_url`; `127.0.0.1` means the ComfyUI server's machine. See [Strata's API documentation](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md#using-it).

<a id="multitrack-project"></a>

### 🎞️ MultiTrack Project

![multiTrackProject](https://github.com/user-attachments/assets/b4cc13a9-5e64-4361-8b3a-ddf900d04a94)

`easy multitrackProject` manages segment-by-segment generation for MiniMax H3 projects. The editor's dimensions are the **first-pass dimensions**; dual sampling scales up from this size for the second pass. Project files are stored in `ComfyUI/output/easy_media/projects/<project_name>/`, including segment media, project records, and context latents for continuation.

#### Local Tela loaders

Tela supports local MultiTrack rendering with **MiniMax H3** and **MAGI-2**.

On an NVIDIA host running Windows or Linux x86-64, connect `easy telaLoader` → optional `easy telaLoraLoader` nodes → `easy multitrackProject` (`model_loader`). Both loaders output the FastUse-compatible `FAST_MODEL_LOADER` type with a Tela v1 descriptor. FastUse is optional.

1. Click **Install**, use the folder button to choose a directory on the ComfyUI host or enter an absolute path (e.g. `D:\AI\Tela` or `/opt/tela`), and choose a release. The archive can come from GitHub or gh-proxy.com (CN). The installer verifies SHA-256 after downloading. Install weights separately. For an existing installation, click the folder icon next to Tela and save the absolute path to the installation directory, bin directory or executable on the ComfyUI host. The path stays in the host profile. Alternatively, set `EASY_MEDIA_TELA_EXECUTABLE` to the absolute executable path or put `tela` on PATH before first use.
2. For H3, select a diffusion model, text encoder, video VAE and audio VAE. Place diffusion and LoRA safetensors files directly in `models/diffusion_models/` and `models/loras/`. Diffusion `auto` matches filenames containing both `minimax` and `h3` in that directory. It prefers INT8, then NVFP4 (CUDA capability 12.0 or 12.1 only), then INT4/W4A4, then other matches. Ties use filename order. The encoder and VAE menus offer `auto` only when matching [Tela default files](https://github.com/sfumato-ai/tela/blob/v0.5.26/docs/cli.md#L58-L67) are present locally. Otherwise select each file manually. The selected video VAE handles both encoding and decoding. Both sampling stages share the main branch. Spark defaults to `off`. Choose `on` to enable sparse attention without restarting Tela.
3. Click **Start** or queue the project to start automatically. The panel shows the process ID, version and free VRAM. When weights or engine settings change, Tela logs a warning and automatically restarts the managed process if it is idle and unshared. Freeing VRAM leaves the process running. Chain LoRAs without restarting. Set strength to 0 to skip a LoRA.
4. The dedicated `easy-media` profile defaults to `127.0.0.1:8766` in `~/.config/tela/profiles.json` (override with `TELA_PROFILES_FILE`). The installer downloads and extracts files in your selected directory, then saves the location after installation succeeds. You can change it on the next update.

**MAGI-2 companions**. The loader searches [Alissonerdx layouts](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/SETUP_GUIDE.md) and extra ComfyUI model directories. Choose Qwen3.5-27B, Wan2.2 video VAE and EAR audio VAE manually or use auto. PyTorch 2.6+ converts .pth and .pyt files to temporary local safetensors. Tokenizer lookup starts beside the selected encoder, then checks tokenizer and text_encoders. Turbo VAE is detected under vae. Audio statistics are located in or beside the checkpoint first, then under vae and diffusion_models.

**Sharded weights**. Put each model in a nested directory such as `models/diffusion_models/MAGI-2/` or `models/text_encoders/Qwen/`. Include `model.safetensors.index.json`, `diffusion_pytorch_model.safetensors.index.json`, or a single other `*.safetensors.index.json` and all shards referenced by its `weight_map`. Refresh the model list and select the directory by name.

**Updating Tela.** Stop the engine and click **Update**. Choose an [upstream release](https://github.com/sfumato-ai/tela/releases) or an [unofficial Windows slim build](https://github.com/yolain/tela-slim-ci/releases), marked as stable or a dated snapshot. Automatic installation matches the first visible GPU and driver CUDA level, preferring cu134 from CUDA 13.0 and allowing cu128 from 12.8. Slim builds require matching GPU architecture and runtime DLLs. Missing cudart and cuBLASLt DLLs come from the same CUDA major version in the local Toolkit, previous Tela installation or Python environment. Slim builds omit optional W4A4. The installer switches paths after verification, extraction and a Windows startup check, then removes the previous automatically installed version directory. Manually configured directories and installations still referenced by another profile are preserved. Keep personal files outside version directories. For manual downloads, extract the selected archive and set **Executable path**.

The install and update dialog opens on Slim CI. For Linux, select Upstream. Slim releases and SHA-256 metadata come from [jsDelivr](https://cdn.jsdelivr.net/gh/yolain/tela-slim-ci@catalog/releases.json), falling back to [GitHub Raw](https://raw.githubusercontent.com/yolain/tela-slim-ci/catalog/releases.json) and finally the GitHub API. Upstream releases use the GitHub API directly. The dialog caches each source in sessionStorage for the browser tab. Switching sources reuses the saved list. ComfyUI also caches release lists in memory for five minutes. Refresh bypasses this cache. On HTTP 403 or 429, the installer pauses API retries and can reuse cached metadata up to 24 hours old. For frequent API rate limits, set `EASY_MEDIA_TELA_GITHUB_TOKEN` before starting ComfyUI. Use a token limited to public repository reads. Only GitHub API requests receive the token.

**Choose the base model with FastUse.** Connect the first output of `easy telaLoader` (**Tela service config**) to the **开始加载** input of `fast h3Loader`. Connect the H3 loader to MultiTrack Project directly or through LoRA loaders. Choose a single diffusion model in H3 and set the text encoder, both VAEs, Spark and Spectral in Tela Loader. Queue the project to start Tela automatically. Stop the engine before switching weights. The panel shows the local version when available even while stopped.

**MAGI-2 sampling steps.** The `ultra_light`, `light`, `medium`, and `high` presets use 6, 8, 16, and 24 steps respectively. A DMD2 LoRA with nonzero strength changes these to 4, 6, 8, and 10. With `custom`, the input SIGMAS determine the step count.

**Tela live preview.** When you run a project from ComfyUI with [Tela v0.5.26](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26) or later for H3 or [Tela v0.6.4](https://github.com/sfumato-ai/tela/releases/tag/v0.6.4) or later for MAGI-2, the project node automatically refreshes a still image and shows the current sampling step. Click the image to pause updates or jump back to the latest frame. Rendering continues while paused. Earlier versions show job progress only.

#### Encoding and Sampling

1. **Read and encode the task:** Load its prompts and media, build conditioning for text-to-video, first/last frames, last-frame-only, or multimedia references according to the task mode, and create audio/video latents. When audio is locked, encode it and apply sampling constraints.
2. **First pass:** Both `sampling_mode = single` and `dual` generate at the editor's configured dimensions. The first-pass size is not reduced based on `upscale_by`.
3. **Upscale and second pass (`dual` only):** Multiply each configured dimension by `upscale_by`, then align to the nearest multiple of 32 using `round(dimension * upscale_by / 32) * 32`. Upscale the first-pass video latent to this size, recombine it with the audio latent, and sample again. Dual reuses reference conditioning and rebuilds canvas-sized keyframes when dimensions change. Setting `upscale_by = 1.000` skips resizing but still allows a second pass.
4. **Decode and save:** Decode video and audio. For Context segments, trim the repeated guide prefix and extra trailing frames required by the temporal grid before saving the segment.
5. **Continue to the next segment:** Save context and project records, then process subsequent tasks automatically. Shot starts a new shot; Context inherits the previous segment. Finally, output `PROJECT_NAME` for the combine node.

| Setting | Description |
|---------|-------------|
| `model_loader` | First-pass H3 model and shared CLIP, video VAE, and audio VAE; video projects also require the audio VAE |
| `model_loader_2nd` | Optional second-pass H3 model; defaults to the first-pass model. Even when connected, encoding and VAEs still come from the first-pass loader |
| `sampling_plan` | Built-in presets such as `ultra_light`, `light`, `medium`, and `high` select samplers and sigmas for Turbo / non-Turbo models; use `custom` for manual settings |
| `ref2va_mode` | `auto` (default) uses CodecOPSD only when the segment has a reference video and `codecopsd-codec` is available. Otherwise it uses native H3. `native` always uses H3. `custom` exposes the three switches below. |
| `enable_codecopsd` | Resize references and prune tokens. Requires `codecopsd-codec` and FFmpeg with libx264. The upstream node pack is optional. Connect the CodecOPSD LoRA separately to accelerate denoising. |
| `vlm_bf16` | Use BF16 for Qwen3-VL activations on supported devices, even with native H3. VAE precision stays unchanged. |
| `disable_ref_cache` | Re-encode references on each run while keeping the media loading cache. |
| `sampling_mode` | `single`, `dual`, `selflift` or `passthrough`. SelfLift exposes `transition_ratio` and `lowres_scale` and saves separate low- and high-resolution context. Passthrough uses timeline video without sampling. |
| `enabled_tiling` | For Dual and SelfLift high-resolution sampling, select `true` to set `tile_count` from 2 to 8. Defaults to `false`. |
| `sampler` / `sigmas` | Connect both to override first-pass sampling. Second-pass overrides use `sampler_2nd` / `sigmas_2nd`, also as a pair. `custom` requires both inputs for every sampling pass that runs |
| `upscale_by` | Second-pass scale relative to the editor dimensions; default `1.400`, three decimal places, step `0.001` |
| `disable_2nd_noise` | Disables added second-pass noise; it does not skip the second pass |
| `1st_pass_only` | In `dual` mode, runs and checkpoints **only the first pass of the first selected segment**. Disable it on the next run to resume that segment at the second pass |

Alignment uses Python `round`, matching [the H3 latent upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler/blob/main/nodes/minimax_h3_latent_upscaler_3d.py); it is not always upward, and exact ties round to the even integer. For example, `1344 × 768` at `1.400` becomes `1881.6 × 1075.2` before alignment and **`1888 × 1088`** for the second pass. Both upscaling paths use this size, and project records and combined exports retain the resulting dimensions. Single-pass generation and first-pass-only previews keep the editor dimensions; audio-only projects (`32 × 32`) do not upscale. Existing workflows retain their saved multiplier rather than automatically adopting the new default.

To customize presets, copy [h3_sample.json.example](./presets/h3_sample.json.example) to `presets/h3_sample.json` and edit it. **The current built-in dual-sampling presets use separate first- and second-pass sigma schedules.** Do not assume that `light` always splits sigmas and leaves the first pass incomplete. A custom preset with `split_step` explicitly splits one sigma schedule across both passes. Existing custom files take precedence, so review your configuration after upgrading.

#### Second-Pass Upscalers and Dependencies

| `upscale_model` | Upscaling Path | Dependencies |
|-----------------|----------------|--------------|
| An H3 latent upscaler model | Calls the bundled `easy minimaxH3LatentUpscaler` node to upscale the video latent directly to the scaled, aligned second-pass dimensions | Place the [H3 upscaler weights](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) in `ComfyUI/models/latent_upscale_models/`; the external custom-node package is not required |
| `None` | Decode the first-pass video with the VAE → Resize images → Re-encode with the VAE → Second pass | Requires `ImageResizeKJv2` from [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) |

`upscale_model` selects **H3 latent upscaler weights**, which serve a different purpose from the H3 generation model in `model_loader_2nd`. Direct latent upscaling avoids the intermediate video VAE decode/encode round trip, but the second pass still runs at the target resolution; its VRAM requirements do not decrease proportionally. Easy Media includes the inference node and runtime; only the checkpoint is downloaded separately.

The standalone `easy minimaxH3LatentUpscaler` node exposes `enable_temporal_chunking` and `force_unload`. Both default to enabled; MultiTrack's internal latent-upscale path also enables both explicitly. Temporal chunking lowers peak memory for long latents, while forced unload releases the upscaler from VRAM after inference.

For example, download `minimax_h3_latent_upscaler_3d_fp16.safetensors` from the model repository above, place it in the specified directory, restart ComfyUI, and select it under `upscale_model`. Its documentation specifies a 1–4× scaling range. Follow the selected model's supported range even if the project parameter accepts larger values.

#### Context Implementation: Source and Adaptations

Context conditioning is based on [NikoDemon80 / ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context), adapted for project loops and dual sampling. It requires native H3 audio/video keyframe support (ComfyUI 0.34.0+) and checks their placement on first use.

In addition to attaching the previous segment's context conditioning, the project pipeline applies these adaptations:

- **Automatic masked hold:** MultiTrack Project holds the full audio/video prefix (normally 22 frames) in the first-pass latent for newly sampled 24 fps `context` video segments in Single or Dual mode. It preserves later guides and skips masked hold on segments with a locked audio or video track. In standalone graphs, use `masked_hold` on the Motion Context Hard node.
- **Automatic Geiru audio handoff** applies to eligible 24 fps `context` video segments in Single or Dual mode. The project uses the existing 34 extra sampling frames, typically 22 for the repeated prefix and 12 for the trimmed tail. The next masked segment can carry the audio from that trimmed tail past the picture cut and release it over up to 12 audio latent steps. Segments with locked media skip the handoff. If the preceding segment has no saved tail audio, the join uses ordinary continuity.
- **Keyframe-based continuity:** The alternate first-pass video path uses native audio/video keyframes and hard-locks the last five video frames of the repeated prefix. Audio can still be generated wherever the task allows it. Audio-only projects use separate release masks over the copied video and audio prefixes.
- **Separate low- and high-resolution context:** In dual sampling, the first pass uses the previous first-pass context. After upscaling, the video path applies the previous segment's five-frame high-resolution boundary anchor and freezes the current first-pass audio.
- **Context-specific second-pass sigmas:** Built-in presets provide `sigmas_2nd_context = 0.50, 0.30, 0.14, 0.06, 0.0` for second passes with previous-segment context. Explicit custom second-pass sampler or sigma inputs prevent this substitution.
- **Synchronized trimming and clean continuation sources:** By default, the project takes the previous segment's last 22 frames as context and reserves 34 extra generation frames to satisfy H3's temporal grid. After decoding, it removes the repeated prefix and excess tail, retaining the task's required frame count. It then re-encodes context from the actual delivered audio/video range so subsequent segments do not inherit discarded tail frames.
- **Memory-bounded high-resolution context:** Before the next segment starts, the high-resolution continuation latent is reduced to the 22-frame video/audio tail, detached from the full sampling result, and moved to CPU. Project artifacts store the same context-only high-resolution payload after second-pass completion. The complete low-resolution first-pass latent remains saved so a `1st pass only` run can resume its second pass later; runtime context handoffs use a separate trimmed copy.
- **Automatic handoff and resuming across runs:** Context passes automatically between segments in one run. When starting from a later segment, the project loads context from the previous segment's active saved version, without manually wiring Save / Load Latent nodes.

> **Note:** Context continuation requires the previous segment's saved latents; an MP4 alone is insufficient. After changing editor dimensions, scaling factor, or the previous segment's version, check the downstream context chain. Regenerate first-pass checkpoints and context latents created with the old reduced-first-pass sizing before resuming with the new sizing behavior. Existing later segments are not automatically regenerated when an earlier segment changes.

#### Prompting Context Segments (Reference Mode)

A `context` segment starts from the previous segment's **delivered** tail (22 frames, 0.92 s at 24 fps), not from the ending its prompt asked for. Model priors on framing and camera motion mean the two can differ. Those frames are pinned, and text that disagrees with them tends to be rendered *in addition to* them rather than replacing them: a pinned close-up plus a newly described two-shot can come out as both. Write the handoff around what is certain, never around what you intended the previous segment to do.

| Rule | In practice |
|------|-------------|
| Open with a hold | `[Shot 1]` holds the incoming state: the camera keeps its incoming direction and framing, and the subject keeps the incoming pose, action, and lighting. No new composition, arrangement of people, or location. |
| Keep the hold alive | A held frame with nothing happening renders as a freeze. Give the performer a breath, a weight shift, or an eyeline change; only the camera holds still. |
| Change after the hold | No cut, dialogue, or new key action before `00:02.000`. A requested change of framing or location becomes an explicit cut after that point; a change of distance alone is a camera movement. |
| Start in motion | Anything already moving at the join (gait, gesture, camera move, sound) starts mid-motion. Nothing is already finished at the first frame. |
| Stay self-contained | The model sees no earlier prompt text. Define every `<Subject N>` fully and name the location and lighting; avoid "the same" for identity. Only pose, action, and camera may refer to what is incoming. |
| Pictures define identity, not frames | Use `<Picture N>` to define a subject, setting, or style, never as the first frame or composition anchor of `[Shot 1]`. Do not use `<Video N>` or `[video continuation]` for the handoff, because continuation comes from the saved latents. The summary tag stays `[reference generation]`. |
| End in motion before another `context` segment | No "finishes", "arrives", "settles", "centered", or "slows"; no cut or new line of dialogue in the final second; describe the last camera state as a movement or a hold. |

If the next segment needs a specific new framing rather than whatever the previous one happened to end on, use a `shot` segment with a keyframe instead of `context`.

**Automatic application:** when `MultiTrack Task Output` builds a prompt with the default MiniMax reference-mode system prompt, it appends these rules, the incoming ones when the segment is not first and uses `context`, and the outgoing ones when the next segment uses `context`. They reach a rewriting LLM only through the `api` and `llm` prompt formats, because `default` and `promptRelay` do not output a system prompt. Custom system prompts, the base T2VA / I2VA / FL2VA / L2VA prompt, edit mode, and `context_drift` (including the legacy `context_swap`) are left unchanged.

**Timestamps.** Write shot cues from the start of the saved segment. For example, `[Shot 2] At 00:03.000` targets 3 seconds into that clip. MultiTrack adds the context prefix to English and Chinese shot cues and structured Chinese dialogue ranges before conditioning, normally 22 frames (0.917 s at 24 fps). Keep dialogue associated with its shot. H3 interprets the cue through the prompt, so actual speech timing can still vary.

> **Note:** These are conservative defaults based on how the pinned tail works and on third-party field reports, notably the chaining notes in [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) (the hold-then-change pattern). They have not been benchmarked in this project; adjust the `00:02.000` threshold and the wording against your own renders.

#### Generation Ranges, Regeneration, and Version Retention

When tuning Dual upscaling, requeue just the same clip with the same first-pass inputs and seed. A single temporary disk checkpoint holds the latest Dual first pass for reuse. ComfyUI can release the full sampling tensors after saving the clip.

| Setting | Behavior |
|---------|----------|
| `project_name` | Identifies the project directory and records; use the same name when resuming |
| `segment_start_number` | Starting segment, **counting from 1**, unlike the zero-based `task_index` in MultiTrack Task Output |
| `segment_count` | Maximum segments to generate in this run; `-1` processes all remaining segments from the start |
| `project_save = new` | Preserves existing results in the same project and adds versions for regenerated segments, allowing comparison |
| `project_save = override` | Replaces the corresponding segment version. With `segment_count = -1`, clears saved segments from the start onward before regeneration; a first-pass checkpoint being resumed is preserved |

For example, to regenerate only segment 3, set `segment_start_number = 3` and `segment_count = 1`. Choose `project_save = new` to retain the old result for comparison. If segment 3 uses Context, the project must contain compatible context from segment 2. After accepting the new segment 3, regenerate any later Context segments that depend on it.

<a id="multitrack-project-video-combine"></a>

### 🎞️ MultiTrack Project Video Combine

![MultiTrackProjectVideoCombine](https://github.com/user-attachments/assets/976dd4fd-8b69-4adb-8aee-d2269123502a)

`easy multitrackProjectVideoCombine` reads saved video segments from a project. Preview them sequentially on the timeline **without first creating a merged file**. Use the project selector to switch projects or refresh saved results.

#### Automatic and Manual Combining

- **Auto combine (enabled by default):** After project generation finishes, reads the current segments, concatenates them in timeline order, and outputs `VIDEO` and `FILENAME_PREFIX`. Connect an output node such as `SaveVideo` to save the final video.
- **Manual combine:** With Auto combine disabled, the project still generates and saves individual segments, while the combine node updates the preview without sending a merged result downstream. Review and select your clips, wait for the ComfyUI queue to empty, then click **Combine**. Only this node and its downstream nodes are queued; upstream encoding and sampling are not repeated.
- **Saving requirements:** Connect a downstream video save output before combining manually. The combine node provides a temporary merged video; the save node controls the final path and filename. Use `FILENAME_PREFIX` as a naming prefix if desired.

#### Segment Versions and Comparison

After regenerating with `project_save = new`, click a timeline segment to open its video file list:

1. **Select one video:** Use that version for project preview and assembly.
2. **Select two videos:** Enter synchronized comparison to review results from different seeds, prompts, or sampling settings. Each segment allows at most two selected versions at a time.
3. **Keep one after comparing:** Deselect the unwanted version, then combine manually. Selecting two is only for comparison: assembly still uses the primary version (the first in the current selection list), not the comparison layout or both versions together.

Segments display their Shot / Context mode to help review joins. Selecting an older version changes the assembled clip but does not repair already-generated downstream context. If versions end with different motion or audio, regenerate the affected later segments. Deleting a segment version or an entire project also deletes associated files and context; make sure they are no longer needed for resuming.

> **Scope:** This node is for video projects. Audio-only projects with editor dimensions set to `32 × 32` cannot use it to combine video.

### 🎞️ Subtitle To Video

![SubtitleToVideo](https://github.com/user-attachments/assets/58f90eb7-d671-437d-8adf-d8a04a3e261e)

### 🎞️ Compare Videos

![CompareVideos](https://github.com/user-attachments/assets/3bad558c-c5f4-411d-ba4c-b2edee9b9f11)

---

### 🎞️ SaveVideo

![SaveVideo](https://github.com/user-attachments/assets/30e2dcc3-9ed3-4d5f-bb15-69e50c3e8fca)
> Integrated and enhanced the video saving node from the SaveVideoRGBA node package. Supports video export with customizable output path, filename prefix, frame rate, and other parameters.

### 🎞️ Merge Videos From Paths

> Load video files from a list of file paths (or URLs) and concatenate them into a single video output.

The `trim_frame_count` parameter defaults to `-1`, which keeps all frames of the merged video. When set to a value greater than `0`, the node calculates the duration based on the merged video's frame rate and uses FFmpeg to trim the final video.

### 360° panorama frames

Both nodes under `EasyUse/Video` output a chronological `IMAGE` batch. The default 300 frames at 1920×1080 (10 seconds at 30 fps) use about 6.95 GiB of RAM. Process the batch, then connect the images and fps to ComfyUI’s **Create Video** and connect its output to **Save Video**. Reconnect any previous VIDEO links. Street View frames omit the footer.

- **Panorama to 360° Frames** takes one 2:1 image. Choose cylindrical (default) or equirectangular for spherical photos. Reduce pitch or field of view if the camera exceeds the cylinder's vertical coverage.
- **Google Street View to 360° Frames** searches for a place or address when you press Enter above the map. Select a result to center the map, or enter `latitude,longitude` or a full Street View URL. Short links are unsupported. Drag the MapLibre map to pan. Zoom with the wheel or + / −. OpenFreeMap supplies OpenStreetMap vector tiles without an API key. Labels follow the ComfyUI language when available and fall back to local names. Photon search results may use a different language. Click to update the coordinates. Double-click to enter Street View at that point, or select **Street View** to preview the center. Choose **Back to map** to change the selection.
  - Place searches use [Photon](https://github.com/komoot/photon) and [OpenStreetMap](https://www.openstreetmap.org/copyright) data. Coordinates are handled locally. Moving inside the preview does not change the saved location. The export uses the saved coordinates or URL and turns clockwise starting at the heading in the link, or north when omitted. Pitch is fixed at 0° and horizontal field of view at 90°. The default search radius is 50 m. Capture requires at least 640×360 and 12 frames in total.
  - No API key is required. Run `python -m pip install playwright` and `python -m playwright install chromium` in the ComfyUI Python environment. On execution the server opens Street View in an isolated Chromium and captures a full turn frame by frame. Use a location with full coverage and authorization for video export. Page changes, slow loading and consent screens may interrupt capture.

## NVIDIA VFG Frame Interpolation

[Example workflow](example_workflows/NVIDIA%20VFG.json) · Select your clip in Load Video, then connect VIDEO → **NVIDIA VFG Frame Interpolation** → Save Video. Under EasyUse/Video, choose `multiplier` (default 2×, e.g. 12.5 → 25 fps) or `target_fps` (e.g. 24 → 60 fps). The effective ratio must be 1–8×. At 1× the original VIDEO passes through. Audio is preserved and duration is rounded to the nearest output frame.

Install [NVIDIA’s proprietary SDK](https://pypi.org/project/nvidia-vfx/) in ComfyUI’s Python environment with `pip install "nvidia-vfx>=0.2.0.0"`. The wheel (~420 MB) is downloaded separately under NVIDIA’s license. This repository does not redistribute it.

- Windows x64 requires Ada or Blackwell and driver 570.65+. Linux x64 supports Ada, Hopper or Blackwell with driver 570.190+, 580.82+ or 590.44+. RTX 30 series and older GPUs are unsupported.
- Output is 8-bit SDR at the original resolution. The node decodes the full input into memory and rejects estimated output tensors above 8 GiB. Shorten the clip, split it or lower its resolution.

## Development & Testing

1. Create a `config.yaml` file in the ComfyUI-Easy-Media directory and add the following content to enable frontend development mode:

```yaml
WEB_VERSION: dev
```

2. Navigate to the frontend directory and compile the development code for debugging:

```shell
cd frontend && bun install && bun run dev
```

3. After modifying the code, compile for production:

```shell
bun run build:release
```

## Node List

<table>
  <thead>
    <tr>
      <th>Category</th>
      <th>Node ID</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4">🎞️ Multi-Track Editor</td>
      <td>easy multiTrackEditor</td>
      <td>Edit multi-track timelines and pass track information; defer media loading to downstream nodes when there are no Slot references</td>
    </tr>
    <tr>
      <td>easy multiTrackInfoOutput</td>
      <td>Output multi-track dimensions, duration, frame rate, and task count</td>
    </tr>
    <tr>
      <td>easy multiTrackTaskOutput</td>
      <td>Load and output task prompts and media on demand; task_index = -1 outputs media for the entire timeline</td>
    </tr>
    <tr>
      <td>easy multiTrackAddSubtitleToVideo</td>
      <td>Add subtitle track to video track</td>
    </tr>
    <tr>
      <td rowspan="7">🎬 MiniMax H3</td>
      <td>easy minimaxH3ToVideo</td>
      <td>Build MiniMax H3 text-to-video, reference-to-video, or first/last-frame conditioning and latent inputs<br>Shares <a href="#encoding-and-sampling">Ref2VA settings</a> with MultiTrack Project.</td>
    </tr>
    <tr>
      <td>easy MiniMaxH3ReferenceToVideoBridge</td>
      <td>Bridge node for H3 reference conditioning without Autogrow expansion</td>
    </tr>
    <tr>
      <td>easy MiniMaxH3MotionContextHard</td>
      <td>Apply H3 context conditioning with hard video/audio latent continuity</td>
    </tr>
    <tr>
      <td>easy MiniMaxH3HiResContinuity</td>
      <td>Copy previous high-resolution video tail into current upscaled latent</td>
    </tr>
    <tr>
      <td>easy removeH3MotionContextLatent</td>
      <td>Remove H3 Motion Context latent files after a loop finishes</td>
    </tr>
    <tr>
      <td>easy multitrackProject</td>
      <td>Build and execute multi-track MiniMax H3 project with optional first/second-pass sampling</td>
    </tr>
    <tr>
      <td>easy multitrackProjectVideoCombine</td>
      <td>Preview project segments, select versions, compare two videos, and combine automatically or manually</td>
    </tr>
    <tr>
      <td rowspan="5">🎞️ LTX Video</td>
      <td>LTXVAddGuidesFromBatchIndexes</td>
      <td>Add guide images from batch images to specified frame indexes of latent variables</td>
    </tr>
    <tr>
      <td>LTXVMakeRefVideo</td>
      <td>Expand a reference image batch into an IC-LoRA reference video</td>
    </tr>
    <tr>
      <td>easy ltxMultiTrackEncode</td>
      <td>Build Prompt Relay conditioning and LTX video/audio latents</td>
    </tr>
    <tr>
      <td>easy ltxI2VInplaceAndUpsample</td>
      <td>Optionally upscale an LTX video latent and apply an image guide in place</td>
    </tr>
    <tr>
      <td>easy ltxSamplerSimple</td>
      <td>Sample combined LTX audio/video latents and crop video guides</td>
    </tr>
    <tr>
      <td rowspan="4">🎞️ Timeline Editor</td>
      <td>easy timelineEditor</td>
      <td>Load media timeline (prompt, image, audio tracks) and output structured data</td>
    </tr>
    <tr>
      <td>easy timelineInfoOutput</td>
      <td>Output timeline info including formatted prompt, dimensions, and image indexes</td>
    </tr>
    <tr>
      <td>easy timelineSegmentOutput</td>
      <td>Output specific segment data from the timeline</td>
    </tr>
    <tr>
      <td>easy timelineSegmentCount</td>
      <td>Output the total number of segments in the timeline</td>
    </tr>
    <tr>
      <td rowspan="8">📋 Media List Operations</td>
      <td>easy makeImageList</td>
      <td>Combine multiple image inputs into an image list</td>
    </tr>
    <tr>
      <td>easy makeAudioList</td>
      <td>Combine multiple audio inputs into an audio list</td>
    </tr>
    <tr>
      <td>easy splitAudios</td>
      <td>Split an audio list into multiple single-audio outputs</td>
    </tr>
    <tr>
      <td>easy audioMerge</td>
      <td>Merge or concatenate up to six audio inputs</td>
    </tr>
    <tr>
      <td>easy makeVideoList</td>
      <td>Combine multiple video inputs into a video list</td>
    </tr>
    <tr>
      <td>easy splitVideos</td>
      <td>Split a video list into multiple single-video outputs</td>
    </tr>
    <tr>
      <td>easy imageIndexesToIntList</td>
      <td>Convert comma-separated image index string to integer list</td>
    </tr>
    <tr>
      <td>easy splitImages</td>
      <td>Split an image list or batch into multiple single-image outputs</td>
    </tr>
    <tr>
      <td rowspan="7">🎬 Video Operations</td>
      <td>easy panoramaToVideo</td>
      <td>Pan around a 2:1 panorama</td>
    </tr>
    <tr>
      <td>easy streetViewToVideo</td>
      <td>Render frames from a selected Street View location</td>
    </tr>
    <tr>
      <td>easy saveVideo</td>
      <td>Save images and optional audio as video file</td>
    </tr>
    <tr>
      <td>easy getAudioFromVideo</td>
      <td>Extract audio from a VIDEO input</td>
    </tr>
    <tr>
      <td>easy mergeVideos</td>
      <td>Concatenate multiple compatible VIDEO segments</td>
    </tr>
    <tr>
      <td>easy mergeVideosFromPaths</td>
      <td>Load and concatenate videos from file path list, optionally trimming the merged output by frame count</td>
    </tr>
    <tr>
      <td>easy compareVideos</td>
      <td>Preview source and output VIDEO inputs side by side with an interactive comparison slider</td>
    </tr>
    <tr>
      <td rowspan="2">📝 Subtitle</td>
      <td>easy recognizeSubtitle</td>
      <td>Recognize subtitles with Qwen3-ASR or Whisper Large V3; configure SRT/timestamp output, sentence length, and model unloading</td>
    </tr>
    <tr>
      <td>easy addSubtitleToVideo</td>
      <td>Normalize multiline SRT, timestamp, or bracket-formatted text and burn it into a video</td>
    </tr>
    <tr>
      <td rowspan="1">🖼️ Reference & Image</td>
      <td>easy makeRefsCompositeBySam3</td>
      <td>Detect subject in prompt using SAM3 and composite reference images onto canvas</td>
    </tr>
    <tr>
      <td rowspan="2">🔧 Utility</td>
      <td>easy matchLine</td>
      <td>Return zero-based index of the first line containing matching text</td>
    </tr>
    <tr>
      <td>easy apiWorkflowGate</td>
      <td>Determine if the workflow is an API call and pass through preceding input items</td>
    </tr>
    <tr>
      <td rowspan="1">🗣️ Speech to Video (S2V)</td>
      <td>easy berniniS2VConditioning</td>
      <td>Unified Bernini + Wan S2V conditioning: original optional single-speaker audio, spatially masked single-speaker audio, or optional sequential two-speaker audio</td>
    </tr>
  </tbody>
</table>

## Credits

- [OmniShotCut](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut)
- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- [Whisper](https://github.com/openai/whisper)
- [VoxCPM2](https://github.com/OpenBMB/VoxCPM)
- [Bernini S2V](https://huggingface.co/rzgar/Bernini-R-S2V)
- [Kiteretsu77/CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD) — [MiniMax H3 Ref2VA](https://github.com/Kiteretsu77/CodecOPSD/blob/main/comfyui/README_H3_Ref2VA.md) reference resizing and token pruning
- [H3 Motion Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)
- [Drift Control for h3 motion context](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop)
- [MiniMax H3 Latent Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)
- [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod)
- [SelfLift for H3 Sampling](https://github.com/facok/comfyui-SelfLift)
- [Nvidia-RTX-VSR for video](https://github.com/glarsson/fast-rtxvsr)


## Source of Inspiration

- [WhatDreamsCost-ComfyUI](https://github.com/WhatDreamsCost/WhatDreamsCost-ComfyUI)
- [ComfyUI-PromptRelay](https://github.com/kijai/ComfyUI-PromptRelay)
- [ComfyUI-Licon-MSR](https://github.com/liconstudio/ComfyUI-Licon-MSR)
- [ComfyUI-RH-Bernini](https://github.com/RH-RunningHub/ComfyUI-RH-Bernini)


<!-- LINK GROUP -->
[github-forks-link]: https://github.com/yolain/ComfyUI-Easy-Media/network/members
[github-forks-shield]: https://img.shields.io/github/forks/yolain/ComfyUI-Easy-Media?color=8ae8ff&labelColor=black&style=flat-square
[github-license-link]: https://github.com/yolain/ComfyUI-Easy-Media/blob/master/LICENSE
[github-license-shield]: https://img.shields.io/github/license/yolain/ComfyUI-Easy-Media?color=white&labelColor=black&style=flat-square
[github-release-link]: https://github.com/yolain/ComfyUI-Easy-Media/releases
[github-release-shield]: https://img.shields.io/github/v/release/yolain/ComfyUI-Easy-Media?color=f2ff59&labelColor=black&style=flat-square
[github-stars-link]: https://github.com/yolain/ComfyUI-Easy-Media/network/stargazers
[github-stars-shield]: https://img.shields.io/github/stars/yolain/ComfyUI-Easy-Media?color=ffcb47&labelColor=black&style=flat-square
[workflow-shield]: https://img.shields.io/badge/💻-Workflows-efff30?color=e92759&labelColor=black&style=flat-square
[workflow-link]:https://www.runninghub.ai/user-center/1847825328541474818/userPost?inviteCode=rh-v1623
