---
name: easy-media-multitrack-workflow
description: "Create, edit, and optionally run ComfyUI Easy Media MultiTrack workflows from a blank bundled template or a user-provided workflow, including media upload, timeline arrangement, subject or partial video replacement continuity, audio roles, resolution, and MultiTrack Project settings."
---

# Easy Media MultiTrack Workflow

Generate a new workflow JSON that can be reviewed. When the user explicitly requests actual video generation, upload assets and submit the workflow to ComfyUI for execution.

## Select the baseline

There are only two paths:

1. **Generate from the blank template**: When the user explicitly requests a new workflow, starting from a blank template, or has not provided an editable workflow, use `assets/templates/v1.4.0-blank-workflow.json`. Read [references/template-workflow.md](references/template-workflow.md) when template nodes need to be replaced.
2. **Generate from an existing workflow**: When the user provides a workflow or template, use that file as the sole baseline and apply only patches; preserve uninvolved nodes, links, node IDs, groups, layout, and settings. Even if its node graph differs from the bundled template, never replace it with the bundled template.

If the user provides a workflow but explicitly requests rebuilding from a blank template, follow the blank-template path; otherwise prefer the existing-workflow path.

## Editing workflow

1. Preserve the source file. Run `scripts/patch_workflow.py inspect WORKFLOW.json` to confirm the connected `easy multiTrackEditor` / `easy multitrackProject`, resolution, format, FPS, tracks, and project settings.
2. When timeline, resolution, or audio roles need to change, read [references/multitrack-schema.md](references/multitrack-schema.md) and generate complete new `track_data`. For a blank template, replace its empty TRACK_DATA with the target content; for an existing object, preserve its ID and unknown fields and generate UUIDs only for new objects.
3. Read [references/upload-api.md](references/upload-api.md) and pass local/URL assets to ComfyUI only when the user explicitly requests upload or execution. Use the user's address; if none is provided, first read `COMFYUI_URL` from the Easy Media package's `config.yaml`, falling back to `http://127.0.0.1:8188` only when the file or field is missing, including an empty value. Write only the paths returned by the interface into TRACK_DATA.
4. When the user explicitly requests a supported loader or attention replacement, perform it in place according to [references/template-workflow.md](references/template-workflow.md); otherwise do not change the node graph.
5. Generate a plan containing only actual changes according to [references/multitrack-schema.md#patch-plan](references/multitrack-schema.md#patch-plan), run a dry run first, then write a new file and inspect it again:

   ```bash
   python3 scripts/patch_workflow.py apply SOURCE.json --plan PLAN.json
   python3 scripts/patch_workflow.py apply SOURCE.json --plan PLAN.json --output RESULT.json --write
   python3 scripts/patch_workflow.py inspect RESULT.json
   ```

6. Recheck node counts, link counts, and non-target-node invariants. Stop when the script reports an ambiguous target, an incompatible schema, or invalid media; do not bypass validation.

## Key decisions

- **Resolution**: Preserve the current value when the user has not expressed an intention. Expressions such as `16:9 0.9mp` select megapixels mode and map the complete `aspect_ratio`; see the schema reference for exact dimensions, auto, shortest/longest, and custom rules.
- **Context subject replacement**: When the user provides a video as a subject or partial-replacement reference, set `content.continuity_mode` to `context_drift` for every target task segment and set `audio_locked: true` on that video track to preserve its visual timeline. When no separate audio lock is specified, use the video's original audio; when a separate audio track is locked, use that audio instead. If the user does not specify segment length, split the task range into consecutive 10-second segments, with the final segment using the remaining duration. See the schema reference for the complete rules.
- **Primary audio / original video audio**: When the original audio must be preserved and drive task duration or rhythm, set `audio_locked: true` on the target audio or video track. At most one track of each type may be locked; one video and one audio track may coexist, with audio taking priority for the locked audio while video continues to constrain the visual timeline.
- **Shared media**: When context segments need the same image, audio clip, or video as a reference, set `shared_reference: true` on that media. For task images, put the field on the `content.images[]` item; for audio/video, put it on the media segment's `content`. Shared images precede private task images and each task still has a maximum of 9 images; each audio or video track may have at most one shared segment, and shared audio uses at most the first 15 seconds of the source. This is cross-task reference media, not track-level `audio_locked`. `speaker_reference` is retained only for legacy workflow compatibility and should not be written in new workflows.
- **Project scope**: Before queueing, recheck `segment_start_number`, `segment_count`, `project_save`, and sampling settings, especially the scope of `override`.
- **Context prompts**: For `task_mode: "ref"` with `continuity_mode: "context"`, follow the context prompt guidance in the schema reference; begin from the previous clip’s actual delivered tail. Use `shot` with keyframes for an explicitly new composition.
- **Full audio and partial video**: Keep one complete project timeline when a master audio track spans all tasks and a reference video covers only part. Lock the audio throughout; the video lock applies only where it overlaps.
- **Sparse shared images**: If the target frontend has not been verified to preserve sparse shared-image IDs, use per-task references to the same asset with stable IDs and `shared_reference: false`; do not re-upload it.
- **H3 workflows**: Inspect first. For workflows without a Project node, edit the editor only. Check the schema reference before changing Project sampling, tiling, reference encoding, or context windows. A context-window group counts as one Project segment. New workflows default to `ref2va_mode: "auto"`.

## Optional: submit for generation

“Create a workflow” authorizes JSON generation only; phrases such as “run,” “execute,” “start generation,” “submit to the queue,” or “generate the media now” explicitly authorize uploading assets and execution.

When the user asks to open or execute in ComfyUI, read [references/execution-api.md](references/execution-api.md) and use `scripts/submit_workflow.py` to submit **UI workflow JSON**. By default, open a new workflow tab and queue it through the native frontend run entry point; use `--no-queue` when the user only wants it opened, and `--mode replace` when the user explicitly wants to replace the current tab. Do not switch to an API-format prompt or POST directly to `/prompt`. If no target is specified and only one page is online, select it automatically; when multiple pages are online, list the clients and ask the user to choose. Use the user's address; if none is provided, read `COMFYUI_URL` from the Easy Media package's `config.yaml`, falling back to `http://127.0.0.1:8188` only when the file or field is missing, including an empty value. All assets must be uploaded to the same instance. After execution, record `request_id` and `prompt_id`, and wait for success, failure, or the user's requested stopping condition; do not report “queued” as “generated.”

## Delivery

Report the baseline path, output file, target node IDs, resolution, timeline summary, media paths, subject-replacement continuity mode, locked/shared media tracks, project settings, and whether the graph structure was preserved. If execution occurred, also report the ComfyUI address, `prompt_id`, final status, and output summary.
