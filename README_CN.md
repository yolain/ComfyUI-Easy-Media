<div align="center">

<img src="https://github.com/user-attachments/assets/fb602a3c-4a2a-48da-8c44-d36417f4633b" height="120">
<h1>ComfyUI-Easy-Media</h1>

[English Docs](./README.md) | [变更日志](./CHANGELOG_CN.md)

这是一个用于简化媒体加载和视频处理管道构建的 ComfyUI 自定义节点包。它提供了直观的节点，通过用户友好的参数简化媒体资源的编辑与加载，从而更轻松地构建和配置视频处理工作流。

[![][github-release-shield]][github-release-link]
[![][github-stars-shield]][github-stars-link]
[![][github-forks-shield]][github-forks-link]
[![][github-license-shield]][github-license-link]
[![][workflow-shield]][workflow-link]

<img src="https://github.com/user-attachments/assets/cb2ff081-cb73-4d26-87f0-49380c4d6360" style="width:100%">
</div>



## 📦 安装

> [!IMPORTANT]
> 强烈建议您在安装此节点包前，先确保您的系统环境中已经安装了`FFmpeg`

```bash
cd 你的ComfyUI路径/custom_nodes
git clone https://github.com/yolain/ComfyUI-Easy-Media.git
```

## ✏️ 示例工作流

安装完成后，打开 ComfyUI，在左侧侧边栏的 `Templates（模板）` 面板中即可找到内置的示例工作流，查找 `ComfyUI-Easy-Media` 相关条目。

<a id="multitrack-workflow-skill"></a>

### 🤖 使用 Skill 自动生成多轨工作流

节点包附带 `easy-media-multitrack-workflow` Skill，可让 Codex 根据素材和自然语言要求，从内置模板新建或修改已有工作流，自动编排时间线、提示词、衔接模式与采样参数。

```text
使用 $easy-media-multitrack-workflow，根据这些参考图和提示词创建三个各 5 秒的任务，
第一段用分镜，后两段用上下文，生成新的工作流 JSON。
```

默认只生成 JSON；明确要求运行时可上传素材并提交 ComfyUI 执行。安装方法与详细用法见 [Skill 说明](./skills/easy-media-multitrack-workflow/README.md)。

## ✨ 核心功能

<a id="face-beauty"></a>

### 🪄 (New) 面部美化 Face Beauty

![faceBeautify](https://github.com/user-attachments/assets/fd448328-b604-4b61-9fb0-afe50f86c62a)

位于 `EasyUse/Image` 分类，支持面部、比例、眼睛、鼻子、眉毛和嘴巴重塑，以及肤质与妆容调节。

- **`easy faceBeautify`**：选图或连接 IMAGE，通过滑块实时预览，并对比处理前后的效果。
- **`easy faceBeautifyStatic`**：原生数值控件，唇色与腮红使用十六进制颜色；需将 IMAGE 输出接到预览或保存节点执行。

两个节点均输出处理后的 IMAGE 和 `preset_json`。将 JSON 接入静态版的可选 `preset` 插槽，即可复用调节设置处理其他图片。

在 ComfyUI 的 Python 环境安装可选依赖并重启，首次使用时会自动下载 Face Landmarker 模型：

```bash
python -m pip install 'mediapipe>=0.10.20,<0.11'
```

每张图片处理一张人脸，未检测到人脸时保留原图。IMAGE 批次逐帧处理并保留输入分辨率，编辑器预览第一帧；视频处理暂不支持时序稳定。

### 🎞️ 多轨项目流水线 MultiTrack Project Pipeline

![pipeline](https://github.com/user-attachments/assets/0170ae6f-149e-41ba-9bdf-03ec31b0625e)

v1.3.0 新增多轨项目流水线，将时间线编排、逐段生成、上下文衔接和成片合并串起来。目前 **多轨项目节点适配 MiniMax H3**；多轨编辑器本身仍与模型解耦，可以继续接入其他模型工作流。

如果希望通过自然语言自动配置这套流水线，可使用 [工作流生成 Skill](#multitrack-workflow-skill)，从空模板生成或在已有工作流上修改。

```text
多轨编辑器 ── TRACKS_INFO ──→ 多轨项目 ── PROJECT_NAME ──→ 多轨项目视频合并 ── VIDEO ──→ 保存视频
                               ↑
                         model_loader
                    （可选 model_loader_2nd）
```

> [!IMPORTANT]
> **v1.3.0 改为按需加载媒体。** 时间线未引用 Slot 资源时，编辑器不再提前加载整条时间线的图像、音频和视频，`IMAGES`、`AUDIO`、`VIDEO` 输出为 `None`，这是正常行为。使用项目流水线只需连接 `TRACKS_INFO`；旧工作流如需直接获取媒体，请改接 [多轨任务输出](#multitrack-lazy-loading)。

#### 1. 多轨编辑器：编排任务与衔接方式

选择 `MiniMax` 格式，设置目标尺寸、帧率，为各个任务片段填写提示词，并按需要添加参考图、视频或音频。轨道、任务模式与媒体编辑操作见下方 [多轨编辑器介绍](#multitrack-editor)。

新增的 **衔接模式** 决定当前任务如何接续上一段，与文生视频、图生视频、参考生视频等任务模式分别设置：

| 衔接模式 | 生成方式 | 适用场景 |
|----------|----------|----------|
| **分镜（`shot`）** | 当前片段独立生成，不继承上一段的运动和声音上下文 | 新镜头、换场景、需要明显切镜的段落 |
| **上下文（`context`）** | 取上一段生成结果的尾部音视频潜空间，引导当前片段继续运动与声音 | 连续动作、长镜头、需要延续声音的段落 |
| **上下文漂移控制（`context_drift`）** | 一采对复制的视频前缀施加漂移控制：每个采样步按噪声调度更新去噪掩码，允许远离衔接处的画面变化，并逐渐收紧至固定边界，以延续运动同时控制画面漂移；音频在衔接处软过渡。二采使用常规高分辨率锚点，不再施加漂移控制。 | 需要延续上一段运动，同时改变主体或外观的片段 |
| **上下文(窗口)（`context_window`）** | 起始片段和窗口子片段同批生成并保存，各任务使用自己的提示词和参考素材 | 在 MiniMax H3 多轨项目中用多段提示词延续同一镜头 |

第一段作为起始镜头使用分镜模式；后续片段可逐段切换，也可多选任务片段统一调整。例如“分镜 → 上下文 → 上下文 → 分镜”表示先连续生成三段，再开启一个新镜头。此设置影响**生成阶段**，并非合并时添加的淡入淡出转场；上下文也不能保证任意场景或提示词变化都能无缝接续。

连续多选任务片段并选择 **上下文(窗口)** 即可建组。选区首段是起点，除最后一段外，各段时长须相同。编辑器会显示 `1`、`1-2`、`1-3` 等编号，项目按片段 `1` 执行整组。拆开已生成的窗口组后，如果从后面的编号执行队列，项目会报错并指出应从哪一段重新生成。该模式支持单次和双次采样，需要包含 `MiniMaxH3ContextWindows` 节点的 ComfyUI 版本。

提示词下方的参数对整个窗口组生效。**动作接续**默认为 70%，设为 0% 时从第一步开始联合采样。**上下文重叠**默认为 39 帧，按 5、22、39、56… 帧调整。窗口较短时，ComfyUI 会限制实际重叠量。

#### 2. 多轨项目：编码、采样与逐段循环

将编辑器的 `TRACKS_INFO` 接入 `tracks_info`，再接入包含 H3 模型、CLIP、视频 VAE 和音频 VAE 的 `model_loader`。节点会根据任务顺序自动展开执行，不需要再手动搭建片段索引循环：

```text
读取当前任务并按需加载媒体 → 编码提示词与参考条件 → 一采
    →［可选：放大视频潜空间 → 二采］→ 解码音视频 → 裁剪上下文重叠部分
    → 保存片段与上下文 → 处理下一任务 → 输出项目名称
```

每个任务都使用自己的提示词、参考素材和衔接模式。开启上下文时，一采使用上一段对应分辨率的上下文，二采使用上一段最终高分辨率结果维持接缝。项目保存生成的片段或窗口组后继续执行。可指定起始片段和生成数量，也可只生成一采预览后再续跑二采。参数、放大模型依赖及上下文实现的来源与调整见 [多轨项目详细说明](#multitrack-project)。

#### 3. 多轨项目视频合并：预览、选片与输出

将项目的 `PROJECT_NAME` 接入合并节点，便可预览已生成的片段、选择每段采用的版本，并将各段拼接为完整视频。**自动合并**适合一次运行直接出片；关闭后可先检查结果，再点 **合并** 单独执行合并与下游保存，无需重跑模型。同一片段有多个生成版本时，可选择两个视频进行同步对比，选定后再输出。具体操作见 [多轨项目视频合并](#multitrack-project-video-combine)。

<a id="multitrack-editor"></a>

### 🎞️ 多轨编辑器 MultiTrack Editor


> **提示：** 多轨编辑器的优势在于解耦，它只用来做媒体的编辑与加载，不与任何模型绑定，用户可以自由选择任何模型节点来处理多轨编辑器输出的媒体数据。

`easy multiImagesLoader` 沿用多轨编辑器的分辨率选项，最多可按顺序加载 25 张图像。可以通过媒体选择器添加，也可以将图片文件拖入网格；节点按所选分辨率逐张处理，并依照网格顺序输出 IMAGE 列表。

#### 概览

![multiTrackEditor](https://github.com/user-attachments/assets/45dc72fd-d2bc-4df9-9e46-5c3e7fc6aa62)

#### 轨道

| 轨道类型    | 功能描述                                           |
|-------------|----------------------------------------------------|
| 任务轨道    | 支持t2v、i2v、r2v、v2v等多种任务类型定义                |
| 视频轨道    | 导入并管理视频片段，支持多段视频拼接、智能分割镜头           |
| 音频轨道    | 导入并管理音频片段，支持多段音频拼接                   |
| 字幕轨道    | 添加或从音视频中识别            |

- 任务片段是该节点的核心，工作流可根据任务轨道中片段的数量，设计自动循环执行
- 视频轨道添加视频片段时也将自动添加对应时长的任务片段
- 选中任务片段可设置图片、任务类型、用户提示词/系统提示词（根据任务类型会有默认值也可以自行编写）
- 在 `多轨信息输出` 节点将输出视频的宽高尺寸、视频总帧数、帧率、任务数量
- 在 `多轨任务输出` 节点将输出对应片段任务的 用户提示词&系统提示词，用户可自行抉择是否外接LLM节点以进行提示词扩写或结合片段中图像进行反推

#### MiniMax H3 参考模组（RefMod）

安装 `ComfyUI-MiniMaxH3Mod`，将 `.safetensors` 模组放入 `ComfyUI/models/refmods/`。通过 **添加模组** 为每个任务片段添加最多 8 个模组，参考图像单独计数。将同名缩略图放在模组文件旁，即可在用户提示词的 `@` 引用菜单中预览和选择。

多轨项目会自动应用模组。自定义工作流可将多轨任务输出的 `mods` 接到 `MiniMaxH3RefModApply`。**媒体列表转 H3 RefMod 引用** 和 **保存 H3 RefMods 与缩略图** 节点可用于准备创建模组所需的素材，以及保存模组和可选的缩略图。

<a id="multitrack-lazy-loading"></a>

#### v1.3.0 媒体懒加载与旧工作流迁移

编辑器优先传递 `TRACKS_INFO` 中的时间范围、提示词、媒体地址及轨道配置，由下游输出节点在处理对应任务时再加载所需媒体，减少长时间线提前解码、拼接全部资源的开销。媒体元信息探测与前端缩略图、波形预览不等同于工作流中的完整媒体加载。

| 时间线的资源来源 | 编辑器输出行为 | 如何获取媒体 |
|------------------|----------------|--------------|
| 文件或 URL，**没有 Slot 引用** | 输出 `TRACKS_INFO`，媒体输出为 `None` | 将 `TRACKS_INFO` 接到多轨项目或多轨任务输出，由下游按需加载 |
| **有 Slot 引用**，引用上游输入的图像、音频或视频 | 保留即时加载及媒体输出行为；仅请求实际引用的媒体输入类型 | 可继续使用编辑器的媒体输出及配套输出节点 |

旧工作流如果直接连接编辑器的媒体输出，可在中间增加 `多轨任务输出（easy multiTrackTaskOutput）`：

- **逐段处理**：连接 `TRACKS_INFO`，设置 `task_index = 0、1、2…`，获取相应任务范围的媒体。
- **一次获取全部媒体**：设置 `task_index = -1`，获取整条时间线的媒体，替代旧版编辑器直接输出完整媒体的用法。这会恢复完整加载的资源开销。
- **只读尺寸、帧率、总帧数和任务数量**：使用 `多轨信息输出`，无需为了这些信息加载完整媒体。
- **使用多轨项目流水线**：项目内部会调用任务输出，不需要在编辑器和项目之间额外串接任务输出节点。

#### v1.3.x 任务与音频设置

- **任务轨道**支持分镜、上下文、上下文(漂移控制)和上下文(窗口)。多选任务片段时，可批量调整任务模式、衔接模式和参考图尺寸。
- **锁定音频**：用于多轨项目，以输入音频约束画面生成，交付视频使用原始任务音频，避免将其重新生成。与仅作为声音参考的音频用途不同。
- **复用音频**：同一参考音频可供多个任务使用，无需复制到每段下面；参考音频最多使用 15 秒，不因当前任务片段更短而被截断。


#### 适用场景

| 场景 | 描述 | 条件 
|------|------|------|
| 视频生成 | MiniMax H3/wan/bernini/ltx t2v、i2v、r2v | 任务轨道有片段即可
| 视频编辑 | bernini v2v、bernini vi2v、wan animate、ltx video replace、ltx iclora edit/inpaint/outpaint | 视频轨道片段及任务轨道片段必要
| 视频参考 | wan scail2、wan animate、ltx iclora guide | 视频轨道片段及任务轨道片段必要
| 视频配音 | wan infinititalk、longcat avatar、ltx ai2v | 任务轨道片段和音频轨道片段必要
| 视频字幕 | - | 任务轨道有片段即可
| 字幕朗读 | - | 任务轨道与字幕轨道有片段即可

- 仅统计了热门开源模型常见的生成类型，理论上任何视频模型流程都可以通过多轨编辑器作为前置处理工具

#### 额外模型（可选）

| 场景 | 功能说明 | 下载地址 | 本地路径 | 前置依赖
|------|----------|----------|----------|-------------|
| **视频字幕（Whisper）** | 音视频识别生成字幕 | [Whisper Large V3](https://huggingface.co/Comfy-Org/HuMo_ComfyUI/tree/main/split_files/audio_encoders) | models/audio_encoders/ | `pip install openai-whisper` |
| **视频字幕（Qwen3）** | 音视频识别生成字幕 | [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) <br>[Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) | models/Qwen3-ASR/ | `pip install qwen-asr torchaudio` |
| **字幕朗读** | 字幕转语音配音 | [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | models/voxcpm/ |  `pip install voxcpm` |
| **镜头检测** | 智能分割视频镜头 | [OmniShotCut](https://huggingface.co/uva-cv-lab/OmniShotCut/resolve/main/OmniShotCut_ckpt.pth) | models/checkpoints | - |

> **提示：** 部分模型支持通过 Easy-Media 内置的模型下载接口自动下载，模型文件将放置在 `ComfyUI/models/` 目录下。


### 本地 OpenAI 兼容提示词增强

`easy multiTrackPromptEnhancer` 和 `easy multitrackPromptEnhanceToProject` 支持 **openai_compatible (local)**，使用 `/v1/chat/completions`，包括 [Strata](https://github.com/Niko1221/Strata)。保留七项参数：`base_url`、`model_name`、`apikey`、`max_tokens`、`temperature`、`reasoning_effort`、`force_unload`。

`base_url` 默认留空，优先级为节点非空值 → `config.yaml` 的 `OPENAI_LOCAL_BASE_URL` → `http://127.0.0.1:8080/v1`。接受服务根地址、`/v1` 地址、完整 Chat Completions 地址及代理路径前缀。`model_name` 也默认留空：节点填写值优先于 `OPENAI_LOCAL_MODEL_NAME` 配置，否则通过 `/v1/models` 发现唯一模型，同一模型的别名也可识别。服务不支持模型发现，或存在多个不同模型时，需要填写模型名。密钥可选，读取配置或环境变量的 `OPENAI_LOCAL_API_KEY`。

`max_tokens` 默认留空，不发送该字段，使用服务默认输出额度；支持正整数及 STRING/INT 连接。输出包括思考，与输入之和须在服务的上下文容量内。手动额度超限且服务返回 Strata 格式的正数剩余额度时，会仅缩小输出并重试一次，不裁剪输入；其他错误及已无输出空间时仍报错。已有工作流会保留保存的值，需要重新选择新服务选项、清空旧地址或额度才会采用默认行为。

`reasoning_effort` 默认 **high**；直接发送 `none`、`low`、`medium` 或 `high`，不额外发送 `enable_thinking` 或 `chat_template_kwargs`。服务需支持所选等级，Strata 的 `none` 表示关闭思考。只返回最终回答，独立思考字段、思考内容块及内联 `<think>` 块均过滤，只有思考的响应会报错。温度默认 0.7，超时固定 600 秒，其余设置采用服务默认值。支持视觉的模型可接收图像；视频每个最多抽取 24 帧作为图像发送；音频不发送。

两个节点请求本地模型前会卸载 ComfyUI 已加载模型并清理显存缓存，清理失败时停止请求。`force_unload` 默认 **关闭**；开启后，在推理结束时（包括失败）单独调用 `/v1/unload?wait=1` 释放服务模型。适用于 Strata 等支持该接口的服务，其他服务请保持关闭；卸载失败会明确报错。生成请求正文不包含 `force_unload`。Strata 运行在 `base_url` 指向的机器上，`127.0.0.1` 指 ComfyUI 服务所在机器。详见 [Strata 接口说明](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md#using-it)。

<a id="multitrack-project"></a>

### 🎞️ 多轨项目 MultiTrack Project

![multiTrackProject](https://github.com/user-attachments/assets/b4cc13a9-5e64-4361-8b3a-ddf900d04a94)

`easy multitrackProject` 负责管理 MiniMax H3 项目的逐段生成。编辑器中的尺寸是**一采尺寸**，双采样在此基础上放大后进行二采；项目文件保存在 `ComfyUI/output/easy_media/projects/<project_name>/`，包含片段媒体、项目记录以及用于续接的上下文潜空间。

#### 本机 Tela 加载器

Tela 支持在本地使用 **MiniMax H3** 和 **MAGI-2** 渲染多轨项目。

在 Windows 或 Linux x86-64 的 NVIDIA 主机上，可直接连接 `easy telaLoader` → `easy telaLoraLoader`（可选，可串接多个）→ `easy multitrackProject` 的 `model_loader`。两个加载器都输出 FastUse 兼容的 `FAST_MODEL_LOADER`（Tela v1），无需安装 FastUse。

1. 在引擎面板点 **下载**，点击目录旁的文件夹图标选择 ComfyUI 主机上的下载及安装目录，也可手动填写绝对路径（例如 `D:\AI\Tela` 或 `/opt/tela`），选择版本和下载源。可用 GitHub 直连或 gh-proxy.com（CN镜像），安装包下载后校验 SHA-256。只下载引擎，权重需单独准备。已有引擎可点击 Tela 旁的文件夹图标，在 **进程路径** 填写 ComfyUI 主机上的安装目录、bin 目录或可执行文件的绝对路径并保存。路径仅保存在主机配置中。也可在首次使用前设置环境变量 `EASY_MEDIA_TELA_EXECUTABLE` 为可执行文件绝对路径，或将 `tela` 加入 PATH。
2. 使用 H3 时，选择扩散模型、文本编码器、视频 VAE 和音频 VAE。底模和 LoRA 请用 `models/diffusion_models/` 和 `models/loras/` 根目录下的 safetensors 文件。扩散模型仅在根目录有文件名同时包含 `minimax` 和 `h3` 的可选权重时提供 `auto`。优先级依次为 INT8、NVFP4（仅 CUDA 计算能力 12.0 或 12.1）、INT4/W4A4、其他匹配项，同级按文件名排序。文本编码器和两个 VAE 仅在检测到 [Tela 默认文件名](https://github.com/sfumato-ai/tela/blob/v0.5.26/docs/cli.md#L58-L67) 对应的本机权重时提供 `auto`。其他文件请手动选择，所选视频 VAE 同时用于编码和解码。两阶段采样默认共用主分支。Spark 默认为 `off`，选择 `on` 启用稀疏注意力，无需重启引擎。
3. 点 **启动**，或直接运行项目自动启动。面板显示进程号、版本和可用显存。权重或引擎配置变更后，若托管进程空闲且未共享，Tela 会记录警告并自动重启该进程。清理显存会保留进程。LoRA 在每次渲染时生效，强度为 0 时会跳过该项，无需重启。
4. 独立配置 `easy-media` 默认使用 `127.0.0.1:8766`，保存在 `~/.config/tela/profiles.json`（可用 `TELA_PROFILES_FILE` 覆盖）。安装包和临时文件使用所填目录，引擎安装到该目录的版本子目录。安装成功后会记住目录，更新时可修改。

**MAGI-2 配套权重**。支持 [Alissonerdx 的目录布局](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/SETUP_GUIDE.md) 和 ComfyUI 额外模型目录。可自动匹配或手选 Qwen3.5-27B、Wan2.2 视频 VAE 和 EAR 音频 VAE。PyTorch 2.6+ 会将 .pth 和 .pyt 转为本机临时 safetensors。分词器优先从所选编码器旁查找，也会搜索 tokenizer 和 text_encoders。Turbo VAE 从 vae 子目录查找，音频统计优先使用底模目录或其旁边的 audio_latent_stats.safetensors，再查找 vae 和 diffusion_models。

**分片权重**。底模和文本编码器可放在相应模型目录的多级子目录中。目录中须有 `model.safetensors.index.json`、`diffusion_pytorch_model.safetensors.index.json` 或唯一的 `*.safetensors.index.json`，且 `weight_map` 引用的分片须全部存在。刷新模型列表后手动选择目录名。

**更新 Tela。** 停止引擎后点「更新」，选择[上游完整版](https://github.com/sfumato-ai/tela/releases)或[非官方 Windows 瘦身包](https://github.com/yolain/tela-slim-ci/releases)。瘦身包按上游正式版本和日期快照标记。自动安装按第一张可见显卡和驱动支持的 CUDA 版本匹配，CUDA 13.0 及以上优先 cu134，12.8 及以上可用 cu128。瘦身包还需要对应架构和运行库。安装器从本机 CUDA Toolkit、已有 Tela 或 Python 环境补齐同主版本的 cudart 和 cuBLASLt DLL，不包含可选 W4A4 插件。校验、解压和 Windows 启动检查成功后切换运行路径，并删除上一次自动安装的版本目录。手动配置或其他配置仍在使用的目录会保留。请将个人文件放在版本目录之外。无法匹配时，可选其他包并点「手动下载」，解压后在「进程路径」指定程序。

下载和更新弹窗默认显示瘦身版，Linux 请切换至上游完整版。瘦身版依次从 [jsDelivr](https://cdn.jsdelivr.net/gh/yolain/tela-slim-ci@catalog/releases.json)、[GitHub Raw](https://raw.githubusercontent.com/yolain/tela-slim-ci/catalog/releases.json)、GitHub API 获取版本列表和 SHA-256。上游完整版直接查询 GitHub API。弹窗按发布源分别将列表保存到浏览器的 sessionStorage，切换标签或重新打开时直接读取。手动刷新成功后更新缓存。ComfyUI 进程也会缓存列表 5 分钟，手动刷新可跳过缓存。GitHub API 遇到 403 或 429 时会暂停重试，并优先使用 24 小时内的缓存。若经常触发 API 限流，可在启动 ComfyUI 前设置环境变量 `EASY_MEDIA_TELA_GITHUB_TOKEN`，使用仅能读取公开仓库的令牌。令牌仅用于 GitHub API，不发送给安装包镜像。

**通过 FastUse 加载底模。** 将 `easy telaLoader` 的第一个输出「Tela 服务配置」接到 `fast h3Loader` 的「开始加载」，再将 H3 的模型加载器直连多轨项目或先串接 LoRA。此时由 H3 选择单个底模，Tela Loader 提供文本编码器、双 VAE、Spark 和 Spectral 设置。直接运行多轨项目即可自动启动引擎，无需在面板手动启动。切换底模前请先停止引擎。引擎停止时，面板仍会显示可读取的本机版本。

**MAGI-2 采样步数**　按 `ultra_light`、`light`、`medium`、`high` 的顺序，普通模型分别为 6、8、16、24 步，启用非零强度的 DMD2 LoRA 后分别为 4、6、8、10 步。`custom` 由输入的 SIGMAS 决定步数。

**Tela 实时预览**　从 ComfyUI 界面运行项目时，H3 需要 [Tela v0.5.26](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26) 或更高版本，MAGI-2 需要 [Tela v0.6.4](https://github.com/sfumato-ai/tela/releases/tag/v0.6.4) 或更高版本，项目节点会自动刷新单帧预览并显示当前采样步数。点击画面可暂停刷新，再次点击跳到最新画面，渲染会持续进行。低于对应版本时仅显示任务进度。

#### 编码与采样

1. **读取任务并编码**：按当前任务读取提示词和媒体，根据任务模式构建文生、首尾帧、尾帧或多媒体参考条件，并创建音视频潜空间。存在锁定音频时，将音频编码并施加采样约束。
2. **一采**：`sampling_mode = single` 和 `dual` 都按编辑器设定尺寸生成，不再根据 `upscale_by` 反推缩小一采尺寸。
3. **放大与二采（仅 `dual`）**：将设定的宽、高分别乘以 `upscale_by`，再按 `round(尺寸 * upscale_by / 32) * 32` 就近对齐到 32 的倍数。把一采的视频潜空间放大到此尺寸，与音频潜空间重新组合后进行二采；二采复用参考编码，尺寸变化时重新构建与画布尺寸相关的关键帧条件。`upscale_by = 1.000` 时不做尺寸放大，但仍可进行二采。
4. **解码与保存**：解码视频和音频；上下文片段会同步裁掉开头重复的引导部分及末尾用于时间网格对齐的多余帧，再保存当前片段。
5. **继续下一段**：保存上下文与项目记录后，自动处理后续任务。分镜模式重新开始一个镜头，上下文模式继承前一段；最终输出 `PROJECT_NAME` 供合并节点读取。

| 设置 | 说明 |
|------|------|
| `model_loader` | 一采 H3 模型与共用的 CLIP、视频 VAE、音频 VAE；视频项目也需要音频 VAE |
| `model_loader_2nd` | 可选的二采 H3 模型；不接时复用一采模型，接入后也仍使用一采加载器的编码器和 VAE |
| `sampling_plan` | 内置 `ultra_light`、`light`、`medium`、`high` 等预设，根据 Turbo / 非 Turbo 模型选择采样器和 sigmas；也可用 `custom` 自定义 |
| `ref2va_mode` | 默认 `auto` 仅在当前片段包含参考视频且 `codecopsd-codec` 可用时启用 CodecOPSD，否则使用原生 H3。`native` 固定使用原生 H3。`custom` 可分别设置以下三项。 |
| `enable_codecopsd` | 调整参考素材尺寸并剪枝 Token。需要 `codecopsd-codec` 和支持 libx264 的 FFmpeg，无需安装上游节点包。加速去噪需另接 CodecOPSD LoRA。 |
| `vlm_bf16` | 在支持的设备上用 BF16 运行 Qwen3-VL，原生 H3 也可用。VAE 精度不变。 |
| `disable_ref_cache` | 每次重新编码参考素材，保留素材加载缓存。 |
| `sampling_mode` | 可选 `single`、`dual`、`selflift` 或 `passthrough`。SelfLift 展开 `transition_ratio` 和 `lowres_scale`，分别保存低、高分辨率上下文。直通模式直接使用时间线视频，跳过采样。 |
| `enabled_tiling` | 双采和 SelfLift 的高分辨率阶段共用分块设置。默认 `false`，选择 `true` 后可将 `tile_count` 设为 2 到 8。 |
| `sampler` / `sigmas` | 成对接入以覆盖一采采样设置；二采对应 `sampler_2nd` / `sigmas_2nd`，也需成对接入。`custom` 需要为实际运行的每个采样阶段提供这两个输入 |
| `upscale_by` | 相对于编辑器尺寸的二采放大倍率；默认 `1.400`，三位小数，步长 `0.001` |
| `disable_2nd_noise` | 控制是否禁用二采新增噪声，不代表跳过二采 |
| `1st_pass_only` | 在 `dual` 下只执行所选范围中**第一段的一采**并保存检查点；下次关闭此项，可从该段已有检查点继续二采 |

对齐使用 Python `round`，与 [H3 潜空间放大节点](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler/blob/main/nodes/minimax_h3_latent_upscaler_3d.py) 一致，并非固定向上对齐；恰好居中时取偶数。例如 `1344 × 768`、倍率 `1.400`，相乘后为 `1881.6 × 1075.2`，二采对齐尺寸为 **`1888 × 1088`**。两条放大路径采用相同尺寸，项目记录与合并导出也保留实际输出尺寸。单采样和仅一采预览保持编辑器尺寸；纯音频项目（`32 × 32`）不放大。旧工作流保留已保存的倍率，不会自动改成新默认值。

采样预设可参考仓库中的 [h3_sample.json.example](./presets/h3_sample.json.example)，复制为 `presets/h3_sample.json` 后修改。**当前内置双采样预设采用独立的一采、二采sigmas**；不应再将 `light` 一概理解成“拆分 sigmas、未完成一采”。如自定义预设使用 `split_step`，才会将同一sigmas拆到两个阶段。已有自定义文件会优先生效，升级后应检查自己的配置。

#### 二采放大模型与依赖

| `upscale_model` | 放大路径 | 依赖 |
|-----------------|----------|------|
| 选择 H3 潜空间放大模型 | 调用内置的 `easy minimaxH3LatentUpscaler`，直接把视频潜空间放大到乘倍率并对齐后的二采尺寸 | 只需将 [H3 放大模型权重](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) 放入 `ComfyUI/models/latent_upscale_models/`，不再需要安装外部自定义节点包 |
| `None` | 一采视频 VAE 解码 → 图像缩放 → VAE 重新编码 → 二采 | 需要 [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) 的 `ImageResizeKJv2` 节点 |

这里的 `upscale_model` 是 **H3 潜空间放大权重**，与 `model_loader_2nd` 中负责二采的 H3 生成模型用途不同。直接放大潜空间可以省去中间的视频 VAE 解码 / 编码步骤，但二采仍在目标分辨率运行，不意味着高分辨率采样的显存开销也会同比下降。Easy Media 已内置推理节点和运行时代码，只需另外下载模型权重。

独立的 `easy minimaxH3LatentUpscaler` 节点提供 `enable_temporal_chunking` 和 `force_unload`，两项默认开启；多轨内部的潜空间放大路径也会显式开启两项。时序分块可降低长视频潜空间的峰值显存，强制卸载会在推理结束后释放放大模型占用的显存。

例如可从上述模型仓库下载 `minimax_h3_latent_upscaler_3d_fp16.safetensors`，放入指定目录后重启 ComfyUI，再在 `upscale_model` 中选择。该模型文档给出的放大范围为 1–4 倍；即使项目参数允许更大数值，也应遵循所选放大模型的支持范围。

#### 上下文方式的来源与调整

上下文条件逻辑基于 [NikoDemon80 / ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)，适配了项目循环和双采样。它要求 ComfyUI 支持 H3 原生音视频关键帧（ComfyUI 0.34.0+），首次执行时会检查关键帧的实际落点。

相较于只给当前任务附加上一段的上下文条件，项目流水线还做了以下处理：

- **自动掩码锁定**适用于单次或两次采样下尚未一采的 24 fps `context` 视频片段。多轨项目会把完整的音视频前缀（通常为 22 帧）锁进一采潜空间，并保留前缀之后的引导关键帧。带锁定音轨或视频轨的片段会跳过此处理。独立工作流可在 Motion Context Hard 节点上开启 `masked_hold`。
- **Geiru 音频过渡**会自动用于单次或两次采样下符合条件的 24 fps `context` 视频片段。采样沿用原有的 34 帧预留，通常裁掉 22 帧续接前缀和 12 帧尾部。下一段可用原本裁掉的尾部音频跨过画面切点，最多用 12 个音频 latent 步渐退。锁定轨道会跳过此处理。上一段没有保存尾部音频时，该接缝使用普通续接。
- **关键帧衔接**使用原生音视频关键帧，并硬锁定重复前缀的最后 5 帧视频。音频在任务允许的区域继续生成。纯音频项目会在复制的音视频前缀上分别使用渐进释放掩码。
- **分辨率独立的上下文**在双采样中分别使用。一采继承上一段的一采上下文。放大后，视频二采应用上一段的 5 帧高分辨率边界锚点，并冻结当前片段的一采音频。
- **上下文专用二采Sigmas**：当前内置预设提供 `sigmas_2nd_context = 0.50, 0.30, 0.14, 0.06, 0.0`，用于已有前段上下文的二采；显式接入自定义二采采样器或 sigmas 时，不会再替换为该Sigmas。
- **同步裁剪与干净的续接源**：项目默认取上一段尾部 22 帧作为上下文，为满足 H3 时间网格额外预留 34 帧生成空间。解码后去掉重复开头和多余尾帧，保留当前任务所需帧数；再从实际交付的音视频范围重新编码上下文，避免连续续接时误用被裁掉的尾部。
- **限制高分辨率上下文占用**：下一片段开始前，高分辨率续接潜空间只保留 Motion Context 所需的尾部 22 帧音视频数据，与完整采样结果解除存储引用后转移到 CPU；二采完成后项目文件同样只保存这份高分辨率上下文包。低分辨率一采 latent 仍完整保存，保证“只执行一采”后可在下次运行中继续二采；运行时的上下文传递则使用单独的裁剪副本。
- **项目内自动传递与跨次续跑**：同一轮生成自动传递前段上下文；从中间片段开始生成时，从项目中读取前一段的活动版本上下文，无需手工连 Save / Load Latent 节点。

> **注意：** 上下文依赖前一段已保存的潜空间，只有 MP4 文件不足以恢复完整上下文。改变编辑器尺寸、放大倍率或更换前一段版本后，应重新检查后续上下文链。旧版按反算缩小尺寸生成的一采检查点和上下文潜空间，应重新生成后再按新尺寸规则续跑；已有后续片段不会因为前段改变而自动重新生成。

#### 上下文片段的提示词写法（参考模式）

`context` 片段的起点是上一段**实际交付**的尾部（22 帧，24 fps 下 0.92 秒），而不是上一段提示词要求的结尾。模型对构图和镜头运动有自己的先验，两者可能不一致。这些帧是被锁定的，与它们矛盾的文字往往会被渲染成“叠加”而非“替换”：被锁定的近景加上新描述的双人镜头，可能两者同时出现。因此交接处要围绕“确定的事实”来写，不要围绕“你原本希望上一段做到的结尾”。

| 规则 | 做法 |
|------|------|
| 先保持 | `[Shot 1]` 保持进入时的状态：镜头保持来时的方向和构图，主体保持来时的姿态、动作和光线。不要在这里出现新的构图、人物布局或场景。 |
| 让保持有动作 | 什么都不发生的保持帧会被渲染成定格。给人物一次呼吸、重心转移或视线变化；只有镜头保持不动。 |
| 保持之后再变化 | `00:02.000` 之前不要切镜、说台词或出现新的关键动作。要求的构图或场景变化，在此之后写成明确的切镜；仅距离变化则写成镜头运动。 |
| 动作从中途开始 | 接缝处已经在进行的事物（步态、手势、镜头运动、声音）从运动中开始，第一帧不能已经结束。 |
| 自成一体 | 模型看不到前一段的提示词。完整定义每个 `<Subject N>`，写明场景和光线；身份和场景不要用“同一个”“和之前一样”。只有姿态、动作和镜头可以指代“进入时的状态”。 |
| 图片定义身份，不定义画面 | `<Picture N>` 只用来定义主体、场景或风格，不作为 `[Shot 1]` 的首帧或构图锚点。衔接不要使用 `<Video N>` 或 `[video continuation]`，续接来自已保存的潜空间。摘要标签保持 `[reference generation]`。 |
| 后面还有 `context` 片段时，以运动收尾 | 不写“结束”“到达”“落定”“居中”“放慢”；最后一秒不切镜、不开始新台词；最后的镜头状态写成运动或保持。 |

如果下一段需要明确的新构图，而不是上一段碰巧结束的画面，请使用带关键帧的 `shot` 片段，而不是 `context`。

**自动应用：** `MultiTrack Task Output` 使用默认的 MiniMax 参考模式系统提示词构建提示词时，会自动追加这些规则：片段不是第一段且使用 `context` 时追加“进入”规则，下一段使用 `context` 时追加“收尾”规则。规则只会通过 `api` 和 `llm` 两种提示词格式送达改写用的 LLM，`default` 与 `promptRelay` 不输出系统提示词。自定义系统提示词、基础 T2VA / I2VA / FL2VA / L2VA 提示词、编辑模式和 `context_drift`（含旧值 `context_swap`）均不受影响。

**时间戳**从保存片段的起点填写。例如 `[Shot 2] At 00:03.000` 指保存片段的第 3 秒。MultiTrack 在编码提示词前会给中英文镜头时间和结构化的中文对白时间范围补上上下文前缀，通常为 22 帧（24 fps 下约 0.917 秒）。把台词写在对应的镜头里，实际开口时间仍会随 H3 生成结果而变化。

> **注意：** 这些是保守的默认规则，依据是锁定尾部的工作方式以及第三方的实践报告，主要参考 [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) 的串联提示词说明（先保持再变化）。本项目尚未做基准测试，请结合自己的渲染结果调整 `00:02.000` 的阈值和措辞。

#### 指定范围、重生成与版本保留

调整 Dual 放大时，仅重新运行同一片段，并使用相同的一阶段设置与种子。临时目录只保留最近一次 Dual 一阶段检查点。当前片段保存后，ComfyUI 可以释放完整的一阶段采样张量。

| 设置 | 行为 |
|------|------|
| `project_name` | 指定项目目录与记录，续跑时使用相同项目名 |
| `segment_start_number` | 从第几段开始，**从 1 计数**；与多轨任务输出从 0 开始的 `task_index` 不同 |
| `segment_count` | 本轮最多生成多少段；`-1` 表示从起始段处理到末尾 |
| `project_save = new` | 在同一项目下保留既有结果，为重生成片段新增版本，便于后续对比 |
| `project_save = override` | 覆盖对应片段版本；与 `segment_count = -1` 搭配时，会先清理起始段及之后的已保存片段，再重生成（续跑的一采检查点会保留） |

例如只重做第 3 段，可设 `segment_start_number = 3`、`segment_count = 1`；想保留旧结果对比，再选 `project_save = new`。若第 3 段为上下文模式，需要项目里有第 2 段兼容的上下文。确认第 3 段的新版本后，依赖它的后续上下文片段也应重新生成。

<a id="multitrack-project-video-combine"></a>

### 🎞️ 多轨项目视频合并 MultiTrack Project Video Combine

![MultiTrackProjectVideoCombine](https://github.com/user-attachments/assets/976dd4fd-8b69-4adb-8aee-d2269123502a)


`easy multitrackProjectVideoCombine` 从项目读取已经保存的视频片段。预览可以按时间线连续播放各段，**无需先生成完整合并文件**；可通过项目选择器切换项目或刷新已保存的结果。

#### 自动合并与手动合并

- **自动合并（默认开启）**：执行工作流后，等待项目生成完成，读取当前项目片段并按时间线顺序拼接，输出 `VIDEO` 与 `FILENAME_PREFIX`。接入 `保存视频` 等输出节点即可保存成片。
- **手动合并**：关闭自动合并后，项目仍生成并保存各段，合并节点只更新项目预览，不向下游输出合并结果。检查并选好各段后，等待 ComfyUI 队列清空，再点击节点内的 **合并**；它只提交合并节点及其下游，不重新执行上游编码和采样。
- **保存要求**：手动合并前，需要连接下游视频保存输出节点。合并节点本身提供临时合并视频，最终输出路径和文件名由保存节点控制，可使用 `FILENAME_PREFIX` 作为命名前缀。

#### 同一片段的多个版本与对比

使用 `project_save = new` 重生成后，点击时间线中的片段，展开该片段的视频文件列表：

1. **选择一个视频**：将该版本用于项目预览和合并。
2. **选择两个视频**：进入同步对比预览，便于比较不同种子、提示词或采样设置的结果；每个片段最多同时选择两个版本。
3. **对比后保留一个**：取消不采用的版本，再手动合并。双选仅用于对比，合并仍使用主选版本（当前选择列表中的第一个），不会把对比画面或两个版本一起拼进成片。

片段上会标注分镜 / 上下文模式，便于检查接缝。选择旧版本用于合并只会改变选片，不会修复已生成的后续上下文；若版本间动作或声音结尾不同，需要重新生成相应后续段落。删除片段版本或整个项目会同时删除关联文件与上下文，操作前请确认不再需要续跑。

> **适用范围：** 此节点用于视频项目。编辑器尺寸设为 `32 × 32` 的纯音频项目不支持通过该节点合并视频。

### 🎞️ 字幕烧录到视频 Subtitle To Video

![SubtitleToVideo](https://github.com/user-attachments/assets/58f90eb7-d671-437d-8adf-d8a04a3e261e)

#### 🎞️ 对比视频 Compare Videos

![CompareVideos](https://github.com/user-attachments/assets/3bad558c-c5f4-411d-ba4c-b2edee9b9f11)

> 预览源视频和输出视频的输入，支持交互式对比滑块进行左右对比。


### 🎞️ 保存视频 SaveVideo

![保存视频](https://github.com/user-attachments/assets/30e2dcc3-9ed3-4d5f-bb15-69e50c3e8fca)
> 已整合 SaveVideoRGBA 节点包的视频保存节点，并进行了功能完善。支持视频导出，可自定义输出路径、文件名前缀、帧率等参数。

### 🎞️ 从路径合并视频 MergeVideoFromPath

> 从文件路径列表（或 URL）加载视频文件并将其拼接成单个视频输出。

`截取帧数` 参数默认值为 `-1`，表示保留合并后视频的全部帧；当设置为大于 `0` 的数值时，节点会按合并后视频的帧率换算时长，并使用 FFmpeg 截取最终视频。

![保存视频](https://github.com/user-attachments/assets/30e2dcc3-9ed3-4d5f-bb15-69e50c3e8fca)
> 已整合 SaveVideoRGBA 节点包的视频保存节点，并进行了功能完善。支持视频导出，可自定义输出路径、文件名前缀、帧率等参数。


### 360° 环绕帧

在 `EasyUse/Video` 下选择节点。输出为按时间排列的 `IMAGE` 批次，默认 1920×1080、30 fps、10 秒，共 300 帧，约占 6.95 GiB 内存。可先对图像批次做后处理，再将图像和帧率接到官方「创建视频」节点，最后连接「保存视频」。旧工作流需重新连接原有的 VIDEO 输出。街景帧不含底部界面。

- **全景图转 360° 环绕帧** 接收一张 2:1 图片。默认使用柱面投影。球形全景照片请选择「等距柱状」。柱面图的垂直覆盖有限，超出范围时请减小俯仰角或视场角。
- **Google 街景转 360° 环绕帧** 在地图上方输入地名或地址，按 Enter 搜索并选择结果。也可输入 `纬度,经度` 或完整街景链接，不支持分享短链。在 MapLibre 地图上拖动平移，使用滚轮或 + / − 缩放。使用 OpenFreeMap 提供的 OpenStreetMap 矢量底图，无需 API Key。地名跟随 ComfyUI 语言设置，优先匹配简体或繁体中文，缺少译名时显示当地名称。Photon 搜索结果的语言可能与地图不同。单击地图更新坐标，双击进入该位置的街景，或点击「进入街景」预览中心点，再点「返回地图」重新选点。
  - 地名和地址搜索使用 [Photon](https://github.com/komoot/photon) 和 [OpenStreetMap](https://www.openstreetmap.org/copyright) 数据。坐标直接定位。街景内拖动和移动仅用于预览，导出位置以节点保存的坐标或链接为准。从链接中的朝向开始顺时针旋转，缺省朝向为正北。俯仰角固定为 0°，水平视场角为 90°。默认搜索半径 50 米。街景采集要求分辨率至少为 640×360，总帧数至少为 12 帧。
  - 无需 API 密钥。在 ComfyUI 所用的 Python 环境中运行 `python -m pip install playwright` 和 `python -m playwright install chromium`。执行工作流时，服务端在独立的 Chromium 中打开街景并逐帧录制。请确保所选位置有完整街景覆盖，并获得视频导出授权。网络速度、同意弹窗和页面改版可能影响录制。

## NVIDIA VFG Frame Interpolation

打开[示例工作流](example_workflows/NVIDIA%20VFG.json)，在 Load Video 中选择素材，连接 VIDEO → **NVIDIA VFG 视频补帧** → Save Video。节点位于 EasyUse/Video。`multiplier` 按倍率补帧（默认 2 倍，例如 12.5 → 25 fps），`target_fps` 直接指定目标帧率（例如 24 → 60 fps）。有效倍率为 1 至 8 倍，1 倍原样返回。音频原样透传，时长按最接近的输出帧数取整。

在 ComfyUI 的 Python 环境中运行 `pip install "nvidia-vfx>=0.2.0.0"` 安装 [NVIDIA 专有 SDK](https://pypi.org/project/nvidia-vfx/)。约 420 MB 的 wheel 需单独下载，受 NVIDIA 许可协议约束，本仓库不分发该文件。

- Windows x64 要求 Ada 或 Blackwell，驱动 ≥ 570.65。Linux x64 支持 Ada、Hopper 或 Blackwell，驱动要求为 570.190+、580.82+ 或 590.44+。RTX 30 系及更早显卡不支持。
- 输出为原分辨率的 8 位 SDR。节点会将输入整段解码到内存，预估输出张量超过 8 GiB 时会停止。可缩短片段、分段处理或降低分辨率。

## 开发测试

1. 在 ComfyUI-Easy-Media 目录下创建一个 `config.yaml` 文件，添加以下内容，表示使用前端开发环境：

```yaml
WEB_VERSION: dev
```

2. 进入前端目录编译开发环境代码进行调试：

```shell
cd frontend && bun install && bun run dev
```

3. 修改代码后，编译正式环境：

```shell
bun run build:release
```

## 节点列表

<table>
  <thead>
    <tr>
      <th>分类</th>
      <th>节点 ID</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4">🎞️ 多轨编辑器 Multi-Track Editor</td>
      <td>easy multiTrackEditor</td>
      <td>编辑多轨时间线并传递轨道信息；无 Slot 引用时延迟到下游加载媒体</td>
    </tr>
    <tr>
      <td>easy multiTrackInfoOutput</td>
      <td>输出多轨维度、时长、帧率和任务数量</td>
    </tr>
    <tr>
      <td>easy multiTrackTaskOutput</td>
      <td>按需加载并输出任务段提示词和媒体；task_index = -1 时输出整条时间线媒体</td>
    </tr>
    <tr>
      <td>easy multiTrackAddSubtitleToVideo</td>
      <td>将字幕轨道添加到视频轨道中</td>
    </tr>
    <tr>
      <td rowspan="7">🎬 MiniMax H3</td>
      <td>easy minimaxH3ToVideo</td>
      <td>构建 MiniMax H3 文生视频、参考生视频或首尾帧生视频的条件与潜空间输入<br>与 MultiTrack Project 共用 <a href="#编码与采样">Ref2VA 设置</a>。</td>
    </tr>
    <tr>
      <td>easy MiniMaxH3ReferenceToVideoBridge</td>
      <td>用于 H3 参考条件构建的桥接节点，无需 Autogrow 展开</td>
    </tr>
    <tr>
      <td>easy MiniMaxH3MotionContextHard</td>
      <td>应用 H3 上下文条件并硬链接视频/音频潜空间连续性</td>
    </tr>
    <tr>
      <td>easy MiniMaxH3HiResContinuity</td>
      <td>将前一个高分辨率视频尾部复制到当前 upscale 潜空间中</td>
    </tr>
    <tr>
      <td>easy removeH3MotionContextLatent</td>
      <td>在循环结束后删除 H3 Motion Context 潜空间文件</td>
    </tr>
    <tr>
      <td>easy multitrackProject</td>
      <td>构建并执行多轨 MiniMax H3 项目，支持可选的第一/第二遍采样</td>
    </tr>
    <tr>
      <td>easy multitrackProjectVideoCombine</td>
      <td>预览项目片段、选择版本并双视频对比，支持自动或手动合并</td>
    </tr>
    <tr>
      <td rowspan="5">🎞️ LTX Video</td>
      <td>LTXVAddGuidesFromBatchIndexes</td>
      <td>从批量图像添加引导图到潜在变量的指定帧索引</td>
    </tr>
    <tr>
      <td>LTXVMakeRefVideo</td>
      <td>将参考图像批次扩展为 IC-LoRA 参考视频</td>
    </tr>
    <tr>
      <td>easy ltxMultiTrackEncode</td>
      <td>构建 Prompt Relay 条件并生成 LTX 视频/音频潜变量</td>
    </tr>
    <tr>
      <td>easy ltxI2VInplaceAndUpsample</td>
      <td>可选地对 LTX 视频潜变量进行 upscale 并应用图像引导</td>
    </tr>
    <tr>
      <td>easy ltxSamplerSimple</td>
      <td>对组合的 LTX 音视频潜变量进行采样并裁剪视频引导</td>
    </tr>
    <tr>
      <td rowspan="4">🎞️ 时间线编辑 Timeline Editor</td>
      <td>easy timelineEditor</td>
      <td>加载媒体时间线（prompt、图片、音频轨道）并输出结构化数据</td>
    </tr>
    <tr>
      <td>easy timelineInfoOutput</td>
      <td>输出时间线信息，包括格式化的 prompt、尺寸和图片索引</td>
    </tr>
    <tr>
      <td>easy timelineSegmentOutput</td>
      <td>输出时间线的特定片段数据</td>
    </tr>
    <tr>
      <td>easy timelineSegmentCount</td>
      <td>输出时间线中的片段总数</td>
    </tr>
    <tr>
      <td rowspan="8">📋 媒体列表操作 Media List Operations</td>
      <td>easy makeImageList</td>
      <td>将多个图片输入组合成图片列表</td>
    </tr>
    <tr>
      <td>easy makeAudioList</td>
      <td>将多个音频输入组合成音频列表</td>
    </tr>
    <tr>
      <td>easy splitAudios</td>
      <td>将音频列表拆分为多个独立音频输出</td>
    </tr>
    <tr>
      <td>easy audioMerge</td>
      <td>合并或拼接最多 6 个音频输入</td>
    </tr>
    <tr>
      <td>easy makeVideoList</td>
      <td>将多个视频输入组合成视频列表</td>
    </tr>
    <tr>
      <td>easy splitVideos</td>
      <td>将视频列表拆分为多个独立视频输出</td>
    </tr>
    <tr>
      <td>easy imageIndexesToIntList</td>
      <td>将逗号分隔的图片索引字符串转换为整数列表</td>
    </tr>
    <tr>
      <td>easy splitImages</td>
      <td>将图像列表或批次拆分为多个单图像输出</td>
    </tr>
    <tr>
      <td rowspan="6">🎬 视频操作 Video Operations</td>
      <td>easy panoramaToVideo</td>
      <td>将 2:1 全景图转换为环绕帧</td>
    </tr>
    <tr>
      <td>easy streetViewToVideo</td>
      <td>按选定街景位置生成环绕帧</td>
    </tr>
    <tr>
      <td>easy saveVideo</td>
      <td>将图片和可选音频保存为视频文件</td>
    </tr>
    <tr>
      <td>easy getAudioFromVideo</td>
      <td>从 VIDEO 输入中提取音频</td>
    </tr>
    <tr>
      <td>easy mergeVideos</td>
      <td>串联多个兼容的 VIDEO 片段</td>
    </tr>
    <tr>
      <td>easy mergeVideosFromPaths</td>
      <td>从文件路径列表加载并串联视频</td>
    </tr>
    <tr>
      <td rowspan="2">📝 字幕 Subtitle</td>
      <td>easy recognizeSubtitle</td>
      <td>使用 Qwen3-ASR 或 Whisper Large V3 识别字幕，可设置 SRT/时间戳输出、每句长度和模型卸载</td>
    </tr>
    <tr>
      <td>easy addSubtitleToVideo</td>
      <td>将 SRT、时间戳或括号格式的多行字幕文本规范化并烧录到视频中</td>
    </tr>
    <tr>
      <td rowspan="1">🖼️ 参考图与图像 Reference & Image</td>
      <td>easy makeRefsCompositeBySam3</td>
      <td>使用 SAM3 检测提示的主体并组合参考图到画布</td>
    </tr>
    <tr>
      <td rowspan="2">🔧 工具 Utility</td>
      <td>easy matchLine</td>
      <td>返回包含匹配文本的第一行的零基索引</td>
    </tr>
    <tr>
      <td>easy apiWorkflowGate</td>
      <td>判断是否为 API 调用的工作流，透传前面输入项</td>
    </tr>
    <tr>
      <td rowspan="1">🗣️ 语音转视频 Speech to Video (S2V)</td>
      <td>easy berniniS2VConditioning</td>
      <td>统一 Bernini + Wan S2V 条件处理，保留可选单人全画面音频，并支持单人遮罩或可选双人顺序音频</td>
    </tr>
  </tbody>
</table>

## Credits

- [OmniShotCut](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut)
- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- [Whisper](https://github.com/openai/whisper)
- [VoxCPM2](https://github.com/OpenBMB/VoxCPM)
- [Bernini S2V](https://huggingface.co/rzgar/Bernini-R-S2V)
- [Kiteretsu77/CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD) — [MiniMax H3 Ref2VA](https://github.com/Kiteretsu77/CodecOPSD/blob/main/comfyui/README_H3_Ref2VA.md) 参考素材尺寸调整与 Token 剪枝
- [H3 Motion Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)
- [Drift Control for H3 motion context](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop)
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
[workflow-link]:https://www.runninghub.cn/user-center/1852215241684750337/userPost?inviteCode=14757185
