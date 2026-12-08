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
that skip. A task window selects retained frames by their presentation timestamps in its
half-open timeline range. Successive task windows share the clip’s sampling phase.
The source-frame mapping follows the VHS OpenCV loader’s floating-point frame clock.

The retained frames play consecutively at the reference FPS. Their duration is
the retained frame count divided by the reference FPS, rounded to the nearest
project frame for timeline placement, with a minimum of one project frame for
a nonempty clip. With a six-second source range, 4 reference FPS and N=3, the
reference VIDEO contains eight frames at 4 FPS and lasts two seconds. The clip
occupies 48 frames on a 24 FPS timeline. Project generation still uses 24 FPS.
With N=1, only resampling and whole-frame quantization affect the duration.

The optional `content.reference_source_range` stores the original trim as
`{ "start": seconds, "end": seconds }` relative to the media. It survives sampling
changes, saving, and output FPS changes. Disabling sampling or locking the track
restores that source trim. Older segments without this field derive the trim
from the segment timeline range and source origin. Other formats and clips
without overrides use the ordinary timing path.

A task window with one sampled source clip exports the retained frames at the
reference FPS. For supported file-backed sources, the decoder seeks to and
decodes the video window needed for the retained frames. The audio stream
is read from its original time origin when a seek is needed.
Sources with irregular timestamps use the full decode path to preserve frame
selection. A window with multiple clips on the same track uses the existing
per-track composite VIDEO and prompt binding. Timeline VIDEO places the sampled
frames on the project clock for the shortened clip duration.

The video preview decodes the absolute, zero-based `reference_base_frame` at
`reference_base_fps` via `POST /easy-media/video/preview-frame`, and selects the
retained frame by its presentation time at the reference FPS. The request's
`fps` and `frame` report the playback rate and post-stride sample index.
Legacy requests with `reference_sampling: true` and no base sequence fields
use the earlier preview grid.
