# v1.4.0 工作流模板与节点替换

模板资产位于 `assets/templates/v1.4.0-blank-workflow.json`。它保留 v1.4.0 的完整节点、连线、分组和布局，用于用户明确要求“新建工作流”或没有可编辑工作流时。

模板校验信息：ComfyUI workflow version `0.4`，21 个节点，26 条 links，SHA-256 `d037220508f647a8241875691f13119a79c17b588d38134d20d5258a5d51e3f2`。

编辑器 14 默认使用 16:9、1 MP（1376 × 768）。当前模板的 Project 15 使用 `single`、`upscale_by: 1.4`、`enabled_tiling: "false"` 和 `ref2va_mode: "auto"`。示例目录中的 Project 流程也使用 1.4 倍二采放大。使用二采模型或自定义采样器前先检查相应节点是否被旁路。

## 从空模板生成

模板的任务轨道和视频轨道均为空。仅在 SKILL.md 选择“空模板生成”路径时使用；通过 `patch_workflow.py` 写入完整目标 TRACK_DATA，不直接修改模板资产。已有工作流路径不得使用本模板覆盖用户文件。

如果不需要替换模型节点，直接以模板为输入应用多轨 plan：

```bash
python3 scripts/patch_workflow.py apply \
  assets/templates/v1.4.0-blank-workflow.json \
  --plan PLAN.json \
  --output NEW-WORKFLOW.json \
  --write
```

根据用户环境替换 loader 或 attention 时，先生成定制模板，再应用多轨 plan。

## 模型加载器替换

模板主模型链为：

```text
UNETLoader (43)
→ ModelAttentionBackend (37)
→ BlockSparseAttention (46)
→ MiniMaxLowVRAMAttention (41)
→ MiniMaxChunkFeedForward (34)
→ LoraLoaderModelOnly (38)
→ ModelPreviewOverrideKJ (26)
→ easy modelLoaderPack (30)
→ easy multitrackProject.model_loader (15)
```

节点 43 加载 B25–49 混合 UNet。节点 37 也通过 LoRA 44 和打包节点 39 连接默认旁路的二采分支。更换共享模型时，使用当前可用或用户指定的 UNet 文件名。

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --replace-loader \
  --loader-node-id 43 \
  --unet-name minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors \
  --weight-dtype default
```

`UNETLoader` 仍需通过后续 VAE、CLIP 和 `easy modelLoaderPack` 组成 `FAST_MODEL_LOADER`；不要直接把 MODEL 接到 MultiTrack Project 的 `model_loader`。

## Attention 后端替换

`PathchSageAttentionKJ` 与 `MiniMaxH3MemoryEfficientSageAttentionPatch` 都接收并输出 MODEL，因此可在节点 37 原位替换，同时保持输入 link 82 和输出 links 84、85。

使用通用 Sage Attention：

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --attention-backend pathch-sage \
  --attention-node-id 37 \
  --sage-attention auto
```

使用 MiniMax H3 省显存 patch：

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --attention-backend minimax-memory-efficient \
  --attention-node-id 37
```

两个替换可以在同一次命令中组合。`customize_template.py` 只修改指定节点，拒绝覆盖源文件，并检查顶层 links、节点数量及其他节点内容保持不变。

## 选择原则

- 用户明确指定节点类型时遵循用户选择。
- 目标自定义节点缺失时，选择用户环境中已安装且兼容的替代项；无法确认可用节点时先询问。
- 不因模板提供某个模型、精度或 attention 后端就默认用户环境也有它。
- 替换后检查 MODEL 链完整，且 `easy modelLoaderPack` 仍收到 model、clip、video VAE 和 audio VAE。
- 只删除节点会留下断链。若用户要求移除而不是替换，必须重接生产者与消费者，并同步节点 input/output links；优先使用同语义的原位替换。
