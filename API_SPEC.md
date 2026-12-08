# MultiTrack workflow data

`TRACK_DATA` is the JSON value of the multi-track widget. `frame_rate`
continues to control the project output FPS and the timeline's frame units.
`start_frame`, `end_frame` (exclusive), and `origin_start_frame` are
expressed in these timeline frames.

In a MiniMax project, a video segment on an unlocked video track may specify
`content.reference_fps`. This is a finite number of source samples per
second, with a minimum value of 1. Omit the property to follow the current
output FPS. `content.reference_interval` is a positive integer stride
in reference frames and defaults to 1. For example, 4 reference FPS with
an interval of 3 samples at source times 0, 0.75, 1.5 seconds, and so on.
A sample uses the source frame at or immediately before its time, and
holds until the next sample. The sample grid starts at source time zero
and retains its phase through trims, splits, and task windows.

The settings preserve the clip's output-frame boundaries and audio timing.
Both settings are ignored in other formats and on video tracks whose
`audio_locked` property is `true`. A clip without overrides keeps its
existing sampling behavior.

The node input and output names are unchanged. The existing
`POST /easy-media/video/preview-frame` route accepts an optional
`reference_sampling: true` to preview a frame on the reference sampling
grid. In that case, `fps` is the effective sample rate
(`reference_fps / reference_interval`) and `frame` is the zero-based
sample index. Omitting `reference_sampling` retains timeline sampling.
No environment variables are required.
