# MultiTrack Data and Arrangement Rules

This reference is for creating or adjusting TRACK_DATA for `easy multiTrackEditor`. The frontend type definitions are in `frontend/src/types/multitrack.ts`, and the execution logic is in `nodes/basic.py`.

## Dynamic resolution

`resolution` is the DynamicCombo widget of `easy multiTrackEditor`. It is not part of TRACK_DATA. When changing it, rebuild the child widgets for the selected mode and synchronize the existing `widgets_values_named` in the workflow. Use `patch_workflow.py` to write `editor.resolution`; do not assume array indexes manually.

| Requirement | `resolution` label | Required child fields |
| --- | --- | --- |
| Output a fixed preset size | For example, `1344 x 768 (16:9)` | Optional `resize_method`, default `stretch` |
| Explicit custom width and height | `width x height (custom)` | `width`, `height`, optional `resize_method` |
| Follow the first video's aspect ratio | `width x height (auto)` | Optional `resize_method` |
| Fix the shortest or longest edge | `width x height (shortest)` / `width x height (longest)` | `resize_to_pixel`, optional `resize_method` |
| Use an aspect ratio and total pixel budget | `width x height (megapixels)` | `aspect_ratio`, `megapixels` |

Selection order: when the user gives exact dimensions, use an existing fixed preset, or custom when no matching preset exists; when the user gives only landscape/portrait or an aspect ratio with a quality/pixel budget, use megapixels; when the user asks to preserve the source-video ratio, use auto; when the user asks for a shortest/longest edge of N, use shortest/longest. Preserve the current setting when the user has not expressed a resolution intent. The model format's default size is only a reference and must not override an explicit request.

### MP and aspect ratios in natural language

Treat case-insensitive `mp`, `Mpx`, `megapixel(s)`, and the Chinese term for megapixels as megapixel units. Expressions such as `0.9mp`, `1 MP`, and `0.8 megapixels` directly select megapixels mode and preserve the numeric value. Map an aspect ratio in the same sentence to the complete DynamicCombo `aspect_ratio` value:

| User ratio | `aspect_ratio` |
| --- | --- |
| `1:1` | `1:1 (Square)` |
| `2:3` | `2:3 (Portrait Photo)` |
| `3:2` | `3:2 (Photo)` |
| `3:4` | `3:4 (Portrait Standard)` |
| `4:3` | `4:3 (Standard)` |
| `9:16` | `9:16 (Portrait Widescreen)` |
| `16:9` | `16:9 (Widescreen)` |
| `21:9` | `21:9 (Ultrawide)` |

For example, “generate a 16:9 video at 0.9mp” can be normalized directly without asking a follow-up question:

```json
{
  "resolution": "width x height (megapixels)",
  "aspect_ratio": "16:9 (Widescreen)",
  "megapixels": 0.9
}
```

Do not convert or round the MP value into dimensions. If only MP is given and the current mode is already megapixels, preserve its `aspect_ratio`; otherwise use `16:9` or `9:16` when the user clearly indicates landscape or portrait, and ask when the orientation remains unclear. Ask when exact dimensions, aspect ratio, and MP contradict one another.

Custom example:

```json
{
  "resolution": "width x height (custom)",
  "width": 1024,
  "height": 576,
  "resize_method": "crop"
}
```

Available `resize_method` values are `stretch`, `resize`, `pad`, `pad (white)`, `pad_edge`, `pad_edge_pixel`, `crop`, and `pillarbox_blur`. Prefer pad/resize when the complete frame must be preserved; choose crop when the canvas must be filled and edge cropping is acceptable. Do not change an existing resize method unless the user asks.

Editor resolution applies only to the first video track; later video tracks retain their own dimensions. Put the main video on the first track when it must use project dimensions. Audio-only H3 Project output uses custom width and height of 32.

## Time semantics

- `start_frame` is inclusive and `end_frame` is exclusive; segment frame count is `end_frame - start_frame`.
- Convert seconds to frames with `round(seconds * frame_rate)`; every segment must have at least 1 frame.
- Segments on one track are sorted by `start_frame` and must not overlap; gaps are allowed. Different tracks of the same type may be arranged independently.
- When segments exist, `total_length` should be the largest `end_frame` across all tracks. When no segments exist, the editor's current default length may be preserved.
- When changing FPS, remap all segment boundaries, `origin_start_frame`, and task markers proportionally in time rather than changing only `frame_rate`.

## Top-level object

```json
{
  "muted": false,
  "volume_db": 0,
  "task_markers": [],
  "task_overview": false,
  "tracks": [],
  "total_length": 240,
  "frame_rate": 24
}
```

Track `type` is `task`, `video`, `audio`, or `subtitle`. Preserve existing unknown fields for compatibility with newer versions.

## Generic tracks and segments

```json
{
  "id": "uuid",
  "name": "Video 0",
  "type": "video",
  "color": "var(--primary)",
  "muted": false,
  "solo": false,
  "volume_db": 0,
  "locked": false,
  "segments": [
    {
      "id": "uuid",
      "start_frame": 0,
      "end_frame": 120,
      "color": "var(--primary)",
      "content": {}
    }
  ]
}
```

When creating a track, prefer the project's existing color tokens: task uses `var(--multitrack-task-bg)` and video uses `var(--primary)`. Preserve the track-specific color of an existing track.

## Task segments

```json
{
  "media_type": "none",
  "task_mode": "ref",
  "continuity_mode": "shot",
  "ref_image_size": "match",
  "images": [],
  "user_prompt": "User prompt",
  "system_prompt": "",
  "user_prompt_variant": "a",
  "user_prompt_b": "",
  "muted": false,
  "volume_db": 0
}
```

- `task_mode`: `default`, `l2v`, `ref`, `edit`, or `passthrough`; passthrough uses timeline video and skips sampling for that task.
- `continuity_mode`: `shot` (an independent shot), `context` (normal context continuity), or `context_drift` (subject-replacement continuity), or `context_window` (context-window group member). The legacy `context_swap` value maps to `context_drift`.
- `ref_image_size`: `match` or `max`.
- `images` allows up to 9 images; order determines Picture-reference order.
- When editing an existing task, preserve its `system_prompt`, prompt variant, continuity, and reference-image strategy unless the user asks to change them.
- If the current variant is `b`, modify `user_prompt_b`; otherwise modify `user_prompt`. Do not switch variants unintentionally.

Task reference image:

```json
{
  "id": "uuid",
  "source_type": "input",
  "file_path": "codex/session-123/reference.png",
  "file_name": "reference.png"
}
```

`source_type` may be `input`, `output`, `local`, `url`, or `slot`. Fields must match the source: use `file_path` for input/output, `local_path` for local, `url` for URL, and `slot_name` for slot. Do not label a local absolute path as `input`.

When context segments repeatedly use the same reference image, set `"shared_reference": true` on the image item. The image becomes a shared image and is automatically placed before each task's private images; the combined total of shared and private images must still be no more than 9. Do not manually copy the same image into every task just to share it.

## Context windows

Use a ComfyUI version with `MiniMaxH3ContextWindows` and single or dual sampling. The first task uses `shot` or `context`; only subsequent group members use `context_window`. Keep each task’s prompt and references, and do not include passthrough tasks. All but the final segment must have equal durations. The first segment, aligned to the H3 grid, must be at least 22 frames, and the group must span more than one window.

Set `context_window_continuation` (0–100, default 70) and `context_window_overlap` (5, 22, 39, 56, … frames; default 39) in the first task’s `content`. The group counts as one Project segment. Split task-marker ranges before grouping.

## Context subject-replacement mode

`context_drift` is the “context subject replacement” continuity mode: it retains the scene and motion context from the previous segment while allowing the model to replace a subject, person, object, or local region based on a reference video. When the user provides a video as a subject-replacement, person-replacement, object-replacement, clothing/face, or other partial-replacement reference, arrange it as follows:

- Set `content.continuity_mode` to `context_drift` for every task segment in the requested range; do not change only the second or later segments. Although the first segment has no previous generated context, keep the same mode so project metadata and later regeneration remain consistent.
- Put the reference video on a video track covering the full target task range. If it must also be used as a cross-task model reference, set `shared_reference: true` on the video segment's `content`.
- Set track-level `audio_locked: true` on that video track so the source video drives generation. Explicitly set `audio_locked: false` on other video tracks. If the original audio should be replaced, lock a separate audio track; it takes priority as the audio source. When preserving only the video's original audio, confirm before locking that the video contains a usable audio track and covers every target task segment.
- Follow explicitly specified segment lengths or boundaries. Otherwise split task segments into consecutive 10-second intervals: each segment has `round(10 * frame_rate)` frames, and the final segment uses the remaining reference-video frames without padding, dropping remainder frames, or creating an empty final segment. The reference video itself may remain one video segment covering the full range; do not duplicate it for every task segment.
- When the user explicitly asks to remove, replace, or not preserve the reference video's original audio, do not automatically lock that video track; follow the user's audio plan.

## Context-segment prompts

For `task_mode: "ref"` and `continuity_mode: "context"`, begin from the actual delivered tail of the previous segment (22 frames, about 0.92 seconds at 24 fps), rather than assuming its requested ending occurred. Keep the incoming camera, composition, pose and lighting first; include small motion, and defer cuts, dialogue and new key actions until around 00:02. Define each subject, scene and lighting independently. Use pictures for identity rather than as the first-frame composition anchor, and avoid video-continuation tags for this mode. If another context segment follows, finish with motion rather than a settled endpoint; use `shot` with keyframes for a deliberate new composition. Shot times are relative to the saved segment.

When `system_prompt` is empty, the task output adds corresponding entry and exit guidance for `api` and `llm` prompt formats; it does not add it for `default`, `promptRelay`, or a custom system prompt.

## Video and audio segments

```json
{
  "media_type": "video",
  "source_type": "input",
  "file_path": "codex/session-123/clip.mp4",
  "file_name": "clip.mp4",
  "duration": 5.0,
  "muted": false,
  "volume_db": 0,
  "speed": 1
}
```

For audio, change `media_type` to `audio`. Obtain the original media duration with `ffprobe` when available; timeline duration is determined by the user's target, cropping, and speed. When the user asks to align media with task segments, reuse the same `[start_frame, end_frame)` instead of relying only on approximately matching seconds.

Preserve existing reference-video `content` fields `reference_fps` (at least 1), `reference_interval` (integer greater than 1), and `reference_source_range` (source start/end seconds). Keep the timeline frame rate unchanged when adjusting reference sampling.

## Audio-lock decisions

`audio_locked` is a track-level field on audio/video tracks. Locking an audio track preserves its audio; locking a video track makes generated visuals follow the video track's timeline and preserves the video's original audio when no audio track is locked. Both locks may coexist; in that case the audio track takes priority as the `audio_lock` source while the video track continues to control the visual timeline. This differs from the track's `locked` field: `locked` only prevents timeline editing and cannot replace `audio_locked`.

```json
{
  "id": "music-track",
  "name": "Master Song",
  "type": "audio",
  "audio_locked": true,
  "muted": false,
  "segments": [
    {
      "id": "song-segment",
      "start_frame": 0,
      "end_frame": 240,
      "content": {
        "media_type": "audio",
        "source_type": "input",
        "file_path": "codex/mv/song.wav",
        "file_name": "song.wav"
      }
    }
  ]
}
```

One TrackData may have at most one audio track with `audio_locked: true` and one video track with `audio_locked: true`. When switching the locked source of one type, explicitly set the other tracks of that type to `false`; do not clear the lock of the other type. Do not write `audio_locked` inside media-segment `content`; the legacy segment-level field exists only for compatibility migration.

Use the following order when interpreting context:

1. When the user provides a video for subject or partial replacement and does not ask to remove or replace its audio, lock that video track.
2. When the user explicitly says “lock,” “primary audio,” “keep the original audio,” or “do not regenerate audio,” use the specified audio/video track.
3. For music videos, lyric videos, beat-synced videos, dance videos, or visuals generated to a song's beat or complete duration, lock the song/music primary track.
4. An announcer, podcast, or dialogue track may also be locked when it is the sole basis for video duration and shot rhythm.
5. Do not automatically treat ordinary background music, ambience, sound effects, character-reference audio, or temporary placeholder audio as the primary locked track unless the user's wording says it drives generation.
6. Preserve an existing locked media track when the user has not asked to replace it, but check that it intersects the task segments being generated.

When multiple audio tracks exist, use names, filenames, durations, track contents, and the user's description to resolve ambiguity. For example, `Master Song` or `Full Song` normally takes priority over `SFX` or `Ambience`. If two or more candidates remain reasonable, stop before generating a patch and ask the user, listing each candidate's track ID, name, filename, and time range. Never choose based only on track order, the first track, or the longest duration.

Before locking, check:

- The locked track contains at least one media segment of the matching type: an audio track must contain `media_type: "audio"`, and a video track must contain `media_type: "video"`. When preserving video audio, also confirm that the source video actually contains an audio track.
- Locked media segments intersect `[start_frame, end_frame)` for every target task segment; when they do not, adjust the timeline or ask the user first.
- A primary audio track normally remains `muted: false`. Do not change unrelated solo, volume, or timeline-edit-lock states just to lock it.
- When the context clearly does not require preserving any original audio, ensure every audio/video track has `audio_locked: false`.

## Shared media

`shared_reference` is a Boolean field on task image items and on the `content` of audio/video segments. When multiple context tasks need the same image, audio clip, or video as a reference, mark that media as shared; it does not need to overlap each task segment on the timeline.

```json
{
  "id": "shared-audio-segment",
  "start_frame": 0,
  "end_frame": 120,
  "content": {
    "media_type": "audio",
    "source_type": "input",
    "file_path": "codex/voice/reference.wav",
    "file_name": "reference.wav",
    "shared_reference": true
  }
}
```

Decision rules:

- When the user says “make this shared media,” “use this image/audio/video as a shared reference for all context segments,” or expresses the same meaning, mark the specified media; do not share media merely because filenames match.
- Put the marker on `content.images[]` for task images. Multiple shared images are allowed; they precede private images for every task, and the total remains at most 9.
- Put the marker on the corresponding media segment's `content` for audio/video. Each audio or video track may have at most one shared segment; when switching it, explicitly set other segments on that track to `false`.
- Shared audio uses the first 15 seconds of the source; shared video uses the source video as the reference video for each task.
- Shared media is cross-task reference media, not timeline audio reuse. Do not set `audio_locked` merely because an audio clip is shared; evaluate `audio_locked` separately only when the user also wants to preserve that audio exactly and use it to drive the timeline.
- When the user wants an audio/video item both as a shared reference and as ordinary timeline output, represent the two roles with separate tracks or segments and mention both roles in the delivery summary.
- `speaker_reference` is a legacy audio-reference field used only to read and migrate old workflows; new or updated workflows should use `shared_reference`.
- When several candidates cannot be distinguished, list the media-item or segment IDs, track names, filenames, durations, or frame ranges and ask the user to choose; do not select the first or longest segment.

## Automatic arrangement decisions

- Prefer explicitly specified shot/segment lengths; otherwise infer them from media duration or timing information in the prompt and state the inference.
- For subject or partial video replacement, split task segments into consecutive 10-second intervals when the user has not specified a segment length; use the remaining duration for the final segment.
- “N seconds per segment” means consecutive ranges `[0,N*fps)`, `[N*fps,2N*fps)`, and so on; do not add an extra boundary frame.
- Put each prompt in its corresponding task segment, reference images in that task segment's `images`, and primary video/audio in their respective media tracks.
- For subject-replacement videos, music videos, or other primary-audio-driven projects, verify locked audio and video coverage separately; lock at most one track of each type.
- Preserve gaps between tracks by default. Remove gaps and shift later segments only when the user requests a compact arrangement.
- Preserve existing segment IDs when adjusting segments whenever possible; generate new UUIDs only for new segments, tracks, or image items.

## MultiTrack Project parameters

- `segment_start_number` is a 1-based Project segment number after context-window grouping.
- `segment_count = -1` processes from the starting index to the end; a nonnegative value limits the number of task segments processed in this run.
- `project_save` is `new` or `override`. With `override` and `count = -1`, execution deletes saved segments after the starting index before generating new ones; explain this clearly before editing.
- `sampling_mode` is `single`, `dual`, `selflift`, or `passthrough`; passthrough processes tasks without sampling or window grouping. `sampling_plan` must be a preset available in the current node. Do not assume that a value from another workflow is supported in the current environment.
- Editor resolution is the first-pass size; `dual` does not reverse-calculate a smaller first pass. Second-pass width and height are `round(editor dimension * upscale_by / 32) * 32`, using Python `round` to choose the nearest multiple and the even integer for exact ties; it is not always rounded upward.
- `upscale_by` is an independent Project parameter with default `1.400`, three decimal places, and step `0.001`; existing workflows retain their saved value. Both upscale paths and combined export use the upscaled, aligned size. For example, `1344 × 768` at `1.400` produces a second pass of `1888 × 1088`. If the user specifies a final output size, check both editor dimensions and the multiplier; do not treat editor dimensions directly as the final dual-sampling size.
- Single sampling and first-pass-only previews retain editor dimensions; `upscale_by = 1.000` does not upscale but can still run a second pass; audio-only projects (`32 × 32`) do not upscale. Legacy first-pass checkpoints and context latents that were generated with reverse-calculated smaller dimensions must be regenerated before continuing under the new rules.
- With dual sampling, `1st_pass_only` saves only the first selected segment’s first-pass checkpoint; disabling it permits continuation from a compatible checkpoint. Do not enable it automatically.
- Project dynamic options are written under `project`. SelfLift accepts `transition_ratio` (0.05–0.95) and `lowres_scale` (0.25–1.0), both defaulting to 0.6. Dual and SelfLift support `enabled_tiling` (`"false"` or `"true"`); when enabled, `tile_count` is 2–8, default 2.
- `ref2va_mode` defaults to `auto`, which selects CodecOPSD only with reference video and an available `codecopsd-codec`; check FFmpeg for libx264. `native` uses native H3; only `custom` accepts `enable_codecopsd`, `vlm_bf16`, and `disable_ref_cache`.

## Patch plan

The plan contains only actual changes. `node_id` may be omitted and located by topology; `editor.resolution` is a complete DynamicCombo setting, and `editor.track_data` is complete TRACK_DATA. Do not put an entire node or workflow in the plan.

```json
{
  "editor": {
    "resolution": {
      "resolution": "width x height (megapixels)",
      "aspect_ratio": "16:9 (Widescreen)",
      "megapixels": 0.9
    },
    "track_data": { "tracks": [], "total_length": 120, "frame_rate": 24 },
    "format": "MiniMax"
  },
  "project": {
    "project_save": "override",
    "segment_start_number": 1,
    "segment_count": -1,
    "sampling_plan": "medium",
    "sampling_mode": "dual",
    "upscale_by": 1.4,
    "enabled_tiling": "false",
    "ref2va_mode": "auto"
  }
}
```
