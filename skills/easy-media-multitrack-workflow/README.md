# Easy Media MultiTrack Workflow Skill

This is the Codex Skill bundled with the ComfyUI Easy Media node package. It creates MultiTrack workflow JSON from either the bundled blank template or a workflow supplied by the user, and can submit the workflow to ComfyUI for execution when the user explicitly requests it.

## What it can do

- Upload local images, videos, and audio to ComfyUI's `input` directory or a specified subdirectory.
- Automatically create and arrange task, video, and audio timeline segments.
- Place user prompts, system prompts, and reference images in the appropriate task segments.
- Based on contexts such as music videos, lyric videos, music-driven edits, or narration-driven projects, automatically identify and lock the primary audio track, while independently locking a video visual timeline when needed.
- When the user requests a new workflow, create it from the bundled v1.4.0 template.
- When the user provides an existing workflow or template, use that file as the sole baseline without replacing its node graph.
- When the user explicitly requests actual generation, upload the assets and submit them to the specified ComfyUI instance. If no address is provided, read `COMFYUI_URL` from the Easy Media package's `config.yaml`; fall back to `http://127.0.0.1:8188` only when the file or field is missing, including an empty value.
- Open a new tab or replace the current tab through the ComfyUI UI workflow interface, then queue it through the native UI path; do not submit an API prompt directly. When multiple pages are online, the target must be specified. See [Submission and execution](references/execution-api.md) for the interface and scripts.
- When explicitly requested, safely replace `MiniMaxH3HybridLoader` with `UNETLoader`, or replace it with a compatible attention backend.
- Adjust the frame rate, segment boundaries, duration, continuity mode, and reference-image strategy.
- When a video is used as a subject or partial-replacement reference, consistently use context subject-replacement continuity, lock the video's original audio, and split tasks into 10-second segments when no segment length is specified.
- Edit H3 timelines with or without a Project node. Project options include single, dual, SelfLift, passthrough, tiling, Ref2VA, and context-window groups.
- When multiple MultiTrack Editors are present, identify the editor actually connected to the project node from the node links.
- Preserve the user's current workflow nodes, links, node IDs, layout, and other settings; change only the target MultiTrack Editor and MultiTrack Project parameters.

The Skill runs a dry run first by default and outputs a new workflow file; it does not overwrite the user's original JSON directly.

When multiple tracks could be the primary audio, the Skill considers track names, filenames, durations, and the user's description. If the choice is still ambiguous, it asks the user to choose instead of defaulting to the first or longest track.

## Installation

### Method 1: Copy to the Codex Skills directory

Run this from the Easy Media package root:

```bash
mkdir -p ~/.codex/skills
cp -R skills/easy-media-multitrack-workflow ~/.codex/skills/
```

If an older version is already installed in the target directory, back up or move the old directory first. Do not nest the new directory like this:

```text
~/.codex/skills/easy-media-multitrack-workflow/easy-media-multitrack-workflow
```

The correct entry point is:

```text
~/.codex/skills/easy-media-multitrack-workflow/SKILL.md
```

### Method 2: Use a symbolic link in a development environment

If you want the installed Skill to update immediately when the node package changes, run this from the package root:

```bash
mkdir -p ~/.codex/skills
ln -s "$(pwd)/skills/easy-media-multitrack-workflow" \
  ~/.codex/skills/easy-media-multitrack-workflow
```

If a file or directory with the same name already exists at the target location, `ln` stops with an error and does not overwrite it. After installation, create a new Codex task to refresh the available Skill list.

## Usage

You can invoke it explicitly:

```text
Use $easy-media-multitrack-workflow to upload these images and videos to input/project-a,
arrange them in the current workflow as 5-second segments, and put each prompt in its
corresponding task segment. This is a music-video project; use the complete song as the
locked audio track and generate the visuals according to the song's timing.
```

You can also describe the task directly. When a request involves an Easy Media MultiTrack workflow, Codex can select this Skill automatically. For example:

```text
Based on my current workflow, modify only the MultiTrack Editor: start at task segment 2
and run 3 segments with the medium sampling plan. Do not replace or delete existing nodes.
```

Example for creating a new workflow:

```text
Use $easy-media-multitrack-workflow to create a new music-video workflow from the bundled
v1.4.0 template. Replace the main model with the default UNETLoader, use the MiniMax H3
memory-efficient attention patch, upload the song and lock its primary audio track, then
arrange the task segments and prompts with context continuity.
```

It is helpful to provide:

- The workflow JSON that needs to be edited.
- The media files or accessible absolute paths.
- The prompt and desired duration for each segment.
- The target frame rate, segment arrangement, and reference-image mapping.
- The target resolution, landscape/portrait or aspect ratio, whether the source-media ratio should be preserved, and the desired resize or crop behavior.
- For music-video, lyric-video, or narration-driven projects, which audio track should be preserved exactly and drive the visuals.
- In a context-segment project, whether the same image, audio clip, or video should be shared as a common reference across all tasks.
- Whether the assets should actually be uploaded or the workflow executed, and the ComfyUI service address. If no address is provided, read `COMFYUI_URL` from the Easy Media package's `config.yaml`; fall back to `http://127.0.0.1:8188` only when the file or field is missing, including an empty value.
- When creating a new workflow, whether the model loader or attention backend should be replaced, and which model files and nodes are actually available in the user's environment.

## Safety behavior

The Skill has only two baseline paths: use the bundled v1.4.0 template when there is no existing workflow or the user explicitly requests a blank-template workflow; when a workflow or template is provided, use that file as the sole baseline and never replace it with the bundled template. The blank template has empty timelines, so the complete target track and segment data must be written before delivery.

The patch script checks:

- Whether the target editor is actually connected to `easy multitrackProject`.
- Whether timeline segments are sorted, overlapping, or contain invalid frame ranges.
- Whether track and segment IDs are duplicated.
- Whether media types and the number of task reference images are valid.
- Whether no more than one audio track and one video track have `audio_locked: true`; when both exist, the audio track supplies the locked audio while the video track preserves the visual timeline.
- Whether the DynamicCombo resolution label matches its child widgets and named widget values are synchronized.
- Whether `shared_reference` appears only on task image items or matching audio/video segments, with at most one shared segment per audio/video track; legacy `speaker_reference` is used only for compatibility migration.
- Whether node counts, links, and non-target node contents are unchanged before and after the edit.

Uploading media and submitting a ComfyUI queue change external state. “Create a workflow” authorizes JSON generation only; upload and execution happen only when the user explicitly requests running, executing, starting generation, or queue submission. If no address is provided, read `COMFYUI_URL` from the Easy Media package's `config.yaml`; fall back to `http://127.0.0.1:8188` only when the file or field is missing, including an empty value.

## Directory structure

```text
easy-media-multitrack-workflow/
├── SKILL.md
├── README.md
├── agents/openai.yaml
├── assets/templates/v1.4.0-blank-workflow.json
├── references/
│   ├── multitrack-schema.md
│   ├── execution-api.md
│   ├── template-workflow.md
│   └── upload-api.md
└── scripts/
    ├── customize_template.py
    └── patch_workflow.py
```

`SKILL.md` is the Codex entry point; `README.md` is for installation and users; the template asset is used to create new workflows; `references` contains data-structure and node-replacement rules; and the scripts safely customize the template, locate nodes, validate patches, and generate new workflow files.
