# MultiTrack workflow data

`TRACK_DATA` is the JSON value of the multi-track widget. `frame_rate`
continues to control the project output FPS and the timeline's frame units.
`start_frame`, `end_frame` (exclusive), and `origin_start_frame` are
expressed in these timeline frames.

An unlocked video segment in a MiniMax project can set `content.reference_fps`
to a finite base rate of at least 1, equivalent to VHS `force_rate`. It follows
the output FPS when omitted. `content.reference_interval` is the integer stride
N (VHS `select_every_nth`) and defaults to 1. The base sequence is created
from source time zero. Frames before the trimmed clip start are skipped, then
indices 0, N, 2N, and so on are kept relative to the first base frame after
that skip. A task window selects the retained frames within its half-open range.
Successive task windows share the clip's sampling phase.
The base-frame mapping follows the VHS OpenCV loader's floating-point frame
clock. At a nominal sample time, its decoded frame can be one native frame
later than a rational time-to-index calculation would select.

The reference VIDEO carries the retained frames once at `reference_fps / N`.
For a six-second clip with output at 24 FPS, base reference FPS of 4 and N of 3
send eight frames spaced 0.75 seconds apart at an effective reference FPS
of 4/3. Clip duration, generation interval, output FPS, and audio placement
continue to follow the timeline. The H3 conditioning implementation uses the
reference clock for tokenizer timestamps and aligns the VAE input internally
to the model's `17k + 5` frame grid. The H3 DiT's video latent grid remains fixed.

The sparse path applies to shared video references and task video tracks with
one source clip in the task window. When a task window contains multiple clips
on the same track, the existing per-track VIDEO and prompt binding use the
timeline frame rate. A single constant-rate VIDEO cannot express arbitrary
per-clip sampling phases, gaps and rates together. Editor timeline VIDEO,
full-timeline and passthrough outputs, other formats, tracks with
`audio_locked: true`, and clips without overrides use normal timeline video.

`POST /easy-media/video/preview-frame` accepts `reference_base_fps` and the
absolute, zero-based `reference_base_frame` to decode a selected source frame.
The preview still sends `fps` and `frame` for the effective rate and the
post-stride sample index. Legacy requests with `reference_sampling: true`
and no base sequence fields retain the earlier preview grid. While playing,
the preview follows the timeline clock and displays selected local-file
frames as they arrive.
