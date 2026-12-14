# MultiTrack 数据与编排规则

本参考用于创建或调整 `easy multiTrackEditor` 的 TRACK_DATA。当前项目的前端类型定义位于 `frontend/src/types/multitrack.ts`，实际执行逻辑位于 `nodes/basic.py`。

## 动态分辨率

`resolution` 是 `easy multiTrackEditor` 的 DynamicCombo widget。它不属于 TRACK_DATA；修改时必须按所选模式重建对应的子 widget，并同步工作流已有的 `widgets_values_named`。使用 `patch_workflow.py` 的 `editor.resolution` 写入，不要手工假设数组下标。

| 需求 | `resolution` 标签 | 必需子字段 |
| --- | --- | --- |
| 输出固定预设尺寸 | 如 `1344 x 768 (16:9)` | 可选 `resize_method`，默认 `stretch` |
| 明确自定义宽高 | `width x height (custom)` | `width`、`height`，可选 `resize_method` |
| 跟随首个视频比例 | `width x height (auto)` | 可选 `resize_method` |
| 固定短边或长边 | `width x height (shortest)` / `width x height (longest)` | `resize_to_pixel`，可选 `resize_method` |
| 按比例和总像素预算 | `width x height (megapixels)` | `aspect_ratio`、`megapixels` |

选择顺序：用户给出精确宽高时用已有 fixed preset，若没有对应预设则用 custom；只给横竖屏或画幅比例与质量/像素预算时用 megapixels；要求保持源视频比例时用 auto；要求“短边/长边为 N”时用 shortest/longest。用户没有表达分辨率意图时保留当前设置。模型 format 的默认尺寸只是参考，不能覆盖用户明确要求。

### 自然语言中的 MP 与比例

把不区分大小写的 `mp`、`Mpx`、`megapixel(s)` 或“百万像素”视为 megapixels 单位。`0.9mp`、`1 MP`、`0.8 megapixels` 等表达直接选择 megapixels 模式，并原样提取数值。同句中的比例映射为 DynamicCombo 的完整 `aspect_ratio` 值：

| 用户比例 | `aspect_ratio` |
| --- | --- |
| `1:1` | `1:1 (Square)` |
| `2:3` | `2:3 (Portrait Photo)` |
| `3:2` | `3:2 (Photo)` |
| `3:4` | `3:4 (Portrait Standard)` |
| `4:3` | `4:3 (Standard)` |
| `9:16` | `9:16 (Portrait Widescreen)` |
| `16:9` | `16:9 (Widescreen)` |
| `21:9` | `21:9 (Ultrawide)` |

例如“生成 16:9 0.9mp 大小的视频”无需追问，直接规范化为：

```json
{
  "resolution": "width x height (megapixels)",
  "aspect_ratio": "16:9 (Widescreen)",
  "megapixels": 0.9
}
```

MP 数值不得换算为宽高或四舍五入。若只有 MP：当前已经是 megapixels 模式则保留其 `aspect_ratio`；否则可根据明确的横屏/竖屏语义选择 `16:9`/`9:16`，仍无法确定时询问。精确宽高、比例与 MP 互相矛盾时也应询问。

custom 示例：

```json
{
  "resolution": "width x height (custom)",
  "width": 1024,
  "height": 576,
  "resize_method": "crop"
}
```

可用 `resize_method` 为 `stretch`、`resize`、`pad`、`pad (white)`、`pad_edge`、`pad_edge_pixel`、`crop`、`pillarbox_blur`。需要保留完整画面时优先 pad/resize，需要铺满画布且允许裁边时选 crop；不要在用户未提出时擅自改变已有 resize method。

编辑器的分辨率只作用于第一条视频轨，后续视频轨保留各自的尺寸。需要按项目尺寸处理的主视频放在第一条视频轨。H3 Project 纯音频输出使用 custom 宽高各 32。

## 时间语义

- `start_frame` 包含，`end_frame` 不包含；片段帧数为 `end_frame - start_frame`。
- 秒转帧使用 `round(seconds * frame_rate)`，每个片段至少 1 帧。
- 同一轨道中的片段按 `start_frame` 排序且不得重叠；允许间隙。不同同类轨道可独立编排。
- 有片段时，`total_length` 应为所有轨道最大 `end_frame`。无片段时可保留编辑器当前默认长度。
- 修改 FPS 时，应按时间比例重映射所有片段边界、`origin_start_frame` 和 task marker，而不是只改 `frame_rate`。

## 顶层对象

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

轨道 `type` 为 `task`、`video`、`audio` 或 `subtitle`。保留现有未知字段，以兼容新版本。

## 通用轨道与片段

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

新建轨道时优先使用项目已有颜色 token：task 为 `var(--multitrack-task-bg)`，video 为 `var(--primary)`。保留现有轨道自己的颜色。

## 任务片段

```json
{
  "media_type": "none",
  "task_mode": "ref",
  "continuity_mode": "shot",
  "ref_image_size": "match",
  "images": [],
  "user_prompt": "用户提示词",
  "system_prompt": "",
  "user_prompt_variant": "a",
  "user_prompt_b": "",
  "muted": false,
  "volume_db": 0
}
```

- `task_mode` 支持 `default`、`l2v`、`ref`、`edit` 和 `passthrough`。直通任务使用时间线视频，跳过本段采样。
- `continuity_mode` 支持 `shot`（独立镜头）、`context`（上下文衔接）、`context_drift`（漂移控制）和 `context_window`（上下文窗口）。旧值 `context_swap` 对应 `context_drift`。
- `ref_image_size`: `match` 或 `max`。
- `images` 最多 9 张，顺序决定 Picture 引用顺序。
- 编辑已有任务时保留未要求改变的 `system_prompt`、prompt variant、连续性和参考图策略。
- 若当前 variant 为 `b`，应修改 `user_prompt_b`；否则修改 `user_prompt`。不要无意切换 variant。

任务参考图：

```json
{
  "id": "uuid",
  "source_type": "input",
  "file_path": "codex/session-123/reference.png",
  "file_name": "reference.png"
}
```

`source_type` 可为 `input`、`output`、`local`、`url` 或 `slot`。字段必须与来源匹配：input/output 用 `file_path`，local 用 `local_path`，url 用 `url`，slot 用 `slot_name`。不要把本机绝对路径标成 `input`。

上下文分段需要反复使用同一张参考图时，可在图片项上设置 `"shared_reference": true`。该图片会成为公用图片，自动排在每个任务片段的私有图片之前；公用和私有图片合计仍不得超过 9 张。当前前端的 `synchronizeSharedTaskImages` 会在后续任务缺少公用图片元数据时生成新 UUID，因此多次归一化相同稀疏原始数据会得到不同 ID；仅凭此代码不能确认 React maximum update depth 或 widget 卸载的完整触发链。未验证目标前端能稳定加载此类数据时，每个任务显式保存私有图片项（`shared_reference: false`）及固定 ID，指向同一已上传文件即可，无需复制或重新上传文件。切换 continuity 模式本身不能修复这个问题。

## 上下文窗口

使用支持 `MiniMaxH3ContextWindows` 的 ComfyUI 和单采或双采。组首任务使用 `shot` 或 `context`，只有后续成员设为 `context_window`。各任务保留自己的提示词与参考素材，组内不能有直通任务。除末段外各段时长必须相同。首段按 H3 网格就近对齐后至少为 22 帧，整组跨度须大于该窗口。

在组首任务的 `content` 设置 `context_window_continuation`（0–100，默认 70）和 `context_window_overlap`（5、22、39、56… 帧，默认 39）。整组只占一个 Project 片段编号。有任务标记时先按标记划分区间，再分组。

## 上下文漂移控制模式

`context_drift` 是“上下文漂移控制”衔接模式：沿用前一段的场景和运动上下文，同时允许模型根据参考视频替换主体、人物、物体或局部区域。用户提供视频作为主体替换、人物替换、物体替换、服装/脸部等局部替换参考时，按以下规则编排：

- 将本次范围内所有 task segment 的 `content.continuity_mode` 设为 `context_drift`；不要只修改第二段或后续片段。首段虽然没有前序生成上下文，也保持同一模式，以便项目元数据和后续重生成一致。
- 参考视频放在 video track，并覆盖需要动作参考的目标 task segment；若工程还有不依赖舞蹈视频的主歌等段落，保留同一完整工程，由完整锁定音频覆盖全部任务，视频只覆盖对应部分。若它还需要跨任务作为模型参考，在视频片段 `content` 上设置 `shared_reference: true`。
- 在该 video track 设置轨道级 `audio_locked: true`，让源视频时间驱动生成；同时只把其他 video track 的 `audio_locked` 显式设为 `false`。若要替换原声，可另锁定一条 audio track，后者会优先作为音频来源。仅沿用视频原声时，锁定前确认视频包含可用音轨并覆盖全部目标 task segment。
- 用户明确指定片段长度或边界时以用户要求为准。否则按连续 10 秒拆分 task segment：每段帧数为 `round(10 * frame_rate)`，最后一段使用参考视频的剩余帧，不补齐、不丢弃余数，也不创建空末段。参考视频本身可保留为覆盖完整范围的单个 video segment，无需为每个 task segment 重复复制。
- 用户明确要求去掉、替换或不保留参考视频原声时，不自动锁定该 video track，并按用户指定的音频方案处理。

## 上下文分段提示词

适用于 `task_mode: "ref"` 且 `continuity_mode: "context"` 的任务；`context_drift`（含旧值 `context_swap`）不适用。该片段的起点是上一段**实际交付**的尾部（22 帧，24 fps 下约 0.92 秒），构图和镜头运动可能与上一段提示词设想的结尾不同，而这些帧是锁定的：与之矛盾的文字往往被渲染成“叠加”而不是“替换”。写或改 `user_prompt` 时：

- **先保持再变化**：开头只写“镜头保持来时的方向与构图，主体保持来时的姿态、动作和光线”，不要把上一段想要的结尾当事实描述，也不要在开头引入新的构图、人物布局或场景。
- **让保持有动作**：给人物一次呼吸、重心转移或视线变化，避免被渲染成定格。
- **变化放在后面**：约 `00:02.000` 之前不切镜、不说台词、不出现新的关键动作；要求的构图或场景变化写成明确的切镜。
- **动作从中途开始**：接缝处已经在进行的事物从运动中开始，不要写成第一帧已经结束。
- **自成一体**：模型看不到前一段提示词；完整定义每个 `<Subject N>`，写明场景和光线，身份和场景不要用“同一个”“和之前一样”。
- **图片只定义身份**：`<Picture N>` 不作为 `[Shot 1]` 的首帧或构图锚点；衔接不使用 `<Video N>` 或 `[video continuation]`。
- **后面还有 `context` 片段时以运动收尾**：不写“结束”“到达”“落定”“居中”“放慢”；最后一秒不切镜、不开始新台词。
- **需要明确的新构图**：改用 `shot` 片段并配关键帧，而不是 `context`。
- 以保存片段的起点填写镜头时间，例如 `[Shot 2] At 00:03.000`。MultiTrack 在编码提示词前会给中英文镜头时间和结构化的中文对白时间范围补上上下文前缀。请把台词写在对应的镜头内，实际开口时间仍随生成结果而变化。

`system_prompt` 为空时，任务输出节点会自动把同样的规则追加到默认的 MiniMax 参考系统提示词（进入规则：该片段不是第一段且使用 `context`；收尾规则：下一段使用 `context`）。规则只通过 `api` 和 `llm` 提示词格式送达改写用的 LLM，`default` 与 `promptRelay` 不输出系统提示词。填写了自定义 `system_prompt` 时不会追加，需要自行写入。

## 视频与音频片段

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

音频把 `media_type` 改为 `audio`。素材原始时长可用 `ffprobe` 获取；时间线时长按用户目标、裁切和速度决定。若用户要求素材与任务片段对齐，应复用相同的 `[start_frame, end_frame)`，不要仅依靠相近秒数。

保留参考视频片段 `content` 中已有的 `reference_fps`（至少 1）、`reference_interval`（大于 1 的整数抽帧间隔）及 `reference_source_range`（源视频的起止秒数）。调整参考采样时保持时间线帧率不变。

## 音频锁定决策

`audio_locked` 是 audio/video 轨道级字段。锁定 audio track 会沿用其音频；锁定 video track 会让生成画面遵循视频轨道时间线，并在没有锁定 audio track 时沿用视频原声。两种锁可以同时存在；此时 audio track 优先作为 `audio_lock` 的音频来源，video track 仍负责画面时间线。它与轨道的 `locked` 不同：`locked` 只禁止时间线编辑，不能代替 `audio_locked`。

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

完整锁定 audio track 可与局部锁定 video track 并存。运行时在当前任务与视频没有交集时不传入视频，仍使用主音频；不要因为部分任务没有视频参考就拆工程或拉伸视频。校验仅在锁定音频连续覆盖选定任务时放行局部视频锁（允许多个首尾相接的音频片段）；没有完整主音频时仍检查锁定媒体与各任务的交集。

同一个 TrackData 最多可有一条 `audio_locked: true` 的 audio track 和一条 `audio_locked: true` 的 video track。切换同类型锁定来源时，应把该类型的其他轨道显式设为 `false`，不要清除另一种类型的锁。不要把 `audio_locked` 写进媒体片段的 `content`；旧版片段级字段仅用于兼容迁移。

根据上下文按以下顺序判断：

1. 用户提供视频用于主体或局部替换且未要求移除/替换原声时，锁定该 video track。
2. 用户明确指定“锁定”“主音轨”“沿用原声”“不要重生成音频”时，使用其指定的 audio/video 轨。
3. MV、音乐视频、歌词视频、卡点视频、舞蹈视频、按歌曲节拍或完整歌曲时长生成画面时，将歌曲/配乐主轨锁定。
4. 旁白、播客或对白是视频时长与镜头节奏的唯一基准时，也可锁定该旁白主轨。
5. 普通背景音乐、环境声、音效、角色参考音频或临时占位音频不自动视为主锁定音轨，除非用户语义表明它负责驱动生成。
6. 已有一条锁定媒体轨且用户未要求更换时，优先保留；但仍要检查它是否与本次要生成的任务片段范围相交。

有多条音轨时先利用名称、文件名、素材时长、轨道内容和用户描述消歧。例如 `Master Song`、`完整歌曲` 通常优先于 `SFX`、`环境声`。如果仍有两条或更多合理候选，停止生成补丁并询问用户，至少列出每个候选的轨道 ID、名称、文件名和时间范围。不得按轨道顺序、第一条音轨或最长时长擅自决定。

锁定前还要检查：

- 锁定轨至少包含一个与轨道类型一致的媒体片段：audio track 对应 `media_type: "audio"`，video track 对应 `media_type: "video"`；锁定视频原声时还要确认源视频确实包含音轨。
- 锁定媒体通常应与每个选定任务相交。锁定音频连续覆盖全部选定任务时，锁定视频可只覆盖部分区间。
- 作为主音频使用时通常保持 `muted: false`。不要为了“锁定”而修改无关的 solo、音量或轨道编辑锁状态。
- 如果上下文明确不需要保留任何原音频，应确保所有 audio/video track 的 `audio_locked` 为 `false`。

## 公用媒体

`shared_reference` 是任务图片项以及音频/视频片段 `content` 中的布尔字段。当多个上下文任务分段需要使用同一张图片、同一段音频或同一段视频作为参考时，将对应媒体设置为公用媒体；它不要求在时间线上与每个任务片段重叠。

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

决策规则：

- 用户说“设为公用媒体”“所有上下文分段都参考这张图/这段音频/这个视频”或表达相同语义时，标记其指定媒体；不要只因文件名相同就自动共享。
- 任务图片的标记写在 `content.images[]` 项上，可以有多张公用图片；它们会排在每个任务的私有图片之前，公用和私有图片总数仍最多为 9。
- 音频/视频的标记写在对应媒体片段 `content` 上，同一音频轨或视频轨最多一个；切换时把该轨其他片段显式设为 `false`。
- 公用音频从源文件开头使用，最多 15 秒；公用视频使用该源视频作为各任务的参考视频。
- 公用媒体是跨任务参考，不等于时间线原声复用。不要仅因为音频设为公用就同时设置 `audio_locked`；只有用户还要求原样保留音频并用它驱动时间线时，才分别评估 `audio_locked`。
- 若用户既要某段音频/视频作为公用参考，又要它按普通时间线语义输出，应使用独立轨道或片段表达两个角色，并在交付摘要中说明。
- `speaker_reference` 是旧版音频参考字段，只用于读取和迁移旧工作流；新建或更新工作流统一写 `shared_reference`。
- 多个候选无法消歧时，列出媒体项或片段 ID、轨道名称、文件名、时长或帧范围，请用户指定；不要按第一项或最长片段选择。

## 自动编排决策

- 用户给出明确镜头/片段长度时优先采用；否则按素材时长或提示词中的时间信息推导，并说明推导。
- 主体或局部视频替换模式在用户未指定片段长度时，固定按 10 秒连续拆分 task segment，最后一段使用剩余时长。
- “每段 N 秒”意味着连续片段 `[0,N*fps)`、`[N*fps,2N*fps)`……；不要在边界额外加 1 帧。
- 将提示词放入对应 task segment；参考图放入该 task segment 的 `images`；主视频和音频放入各自 media track。
- 分别复核锁定音频与视频的覆盖范围，每种类型最多锁定一条轨道。
- 默认保留轨道间空隙。只有用户要求紧凑排列时才消除间隙并顺移后续片段。
- 调整已有片段时尽量保留 segment ID；新建片段、轨道、图片项才生成新 UUID。

## MultiTrack Project 参数

- `segment_start_number` 为分组后从 1 开始的 Project 片段编号。
- `segment_count = -1` 表示从起始索引处理到末尾；非负数限制本次任务片段数量。
- `project_save`: `new` 或 `override`。在 `override` 且 count 为 `-1` 时，执行逻辑会从起始段（含）起删除已保存片段再生成；修改前向用户清楚说明。
- `sampling_plan` 须使用当前节点可用预设。`sampling_mode` 可选 `single`、`dual`、`selflift` 或 `passthrough`。Project 直通模式逐任务处理，跳过采样和窗口分组。
- 动态子参数直接写在 plan 的 `project` 下。`selflift` 可设 `transition_ratio`（0.05–0.95）和 `lowres_scale`（0.25–1.0），默认均为 0.6。双采和 SelfLift 共用 `enabled_tiling`（字符串 `"false"` 或 `"true"`），只有 `"true"` 时可传 `tile_count`（2–8，默认 2）。
- `ref2va_mode` 默认 `auto`，仅当片段有参考视频且 `codecopsd-codec` 可用时选择 CodecOPSD。使用时检查 FFmpeg 是否支持 libx264。`native` 固定使用原生 H3。只有 `custom` 可传布尔值 `enable_codecopsd`（默认 true）、`vlm_bf16`（默认 true）和 `disable_ref_cache`（默认 false）。
- 编辑器分辨率是一采尺寸；`dual` 不会反算缩小一采。二采宽高分别为 `round(编辑器尺寸 * upscale_by / 32) * 32`，采用 Python `round` 就近对齐，恰好居中时取偶数，不是固定向上对齐。
- `upscale_by` 是 Project 的独立参数，默认 `1.400`，三位小数，步长 `0.001`；旧工作流保留已保存的值。两条放大路径及合并导出均使用放大并对齐后的尺寸。例如 `1344 × 768`、倍率 `1.400` 的二采为 `1888 × 1088`。若用户指定最终输出尺寸，应同时核对编辑器尺寸与倍率，不能将编辑器尺寸直接当作双采样的最终尺寸。
- 单采样、仅一采预览保持编辑器尺寸；`upscale_by = 1.000` 不放大但可二采；纯音频项目（`32 × 32`）不放大。旧版反算缩小尺寸的一采检查点和上下文潜空间应重新生成后再按新规则续跑。
- 双采开启 `1st_pass_only` 时只保存所选范围首段的一采检查点。关闭后可从兼容的检查点继续二采。

## 补丁 Plan

Plan 只包含实际变更。`node_id` 可省略并由拓扑定位；`editor.resolution` 是完整 DynamicCombo 设置，`editor.track_data` 是完整 TRACK_DATA。不要把整份节点或工作流放入 plan。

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
