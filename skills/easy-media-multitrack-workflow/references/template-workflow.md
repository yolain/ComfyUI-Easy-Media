# v1.4.0 Workflow Template and Node Replacement

The template asset is `assets/templates/v1.4.0-blank-workflow.json`. Use its complete node graph, links, groups, and layout only for a new or explicitly blank-template workflow.

Template validation: workflow version `0.4`, 21 nodes, 26 links, SHA-256 `d037220508f647a8241875691f13119a79c17b588d38134d20d5258a5d51e3f2`. Editor 14 defaults to 16:9 at 1 MP (1376 × 768); Project 15 defaults to `single`, `upscale_by: 1.4`, `enabled_tiling: "false"`, and `ref2va_mode: "auto"`. Check bypass state before using the second-stage model or custom samplers.

## Generate from the blank template

The template's task and video tracks are both empty. Use it only when SKILL.md selects the blank-template path; write complete target TRACK_DATA with `patch_workflow.py` rather than modifying the template asset directly. The existing-workflow path must not overwrite the user's file with this template.

If no model-node replacement is needed, apply the MultiTrack plan directly to the template:

```bash
python3 scripts/patch_workflow.py apply \
  assets/templates/v1.4.0-blank-workflow.json \
  --plan PLAN.json \
  --output NEW-WORKFLOW.json \
  --write
```

When replacing the loader or attention backend for the user's environment, create a customized template first and then apply the MultiTrack plan.

## Replace the model loader

The template's primary model chain is:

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

Node 43 loads the B25–49 hybrid UNet. Node 37 also connects through LoRA 44 and model-loader pack 39 to the second-pass branch, which is bypassed by default. When changing the shared model, use a filename explicitly supplied by the user or verified in the current environment.

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --replace-loader \
  --loader-node-id 43 \
  --unet-name minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors \
  --weight-dtype default
```

`UNETLoader` must still be combined with the subsequent VAE, CLIP, and `easy modelLoaderPack` nodes to form `FAST_MODEL_LOADER`; do not connect MODEL directly to the MultiTrack Project's `model_loader`.

## Replace the attention backend

`PathchSageAttentionKJ` and `MiniMaxH3MemoryEfficientSageAttentionPatch` both accept and output MODEL; either can replace node 37 in place while preserving input link 82 and output links 84 and 85.

Use the general Sage Attention backend:

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --attention-backend pathch-sage \
  --attention-node-id 37 \
  --sage-attention auto
```

Use the MiniMax H3 memory-efficient patch:

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --attention-backend minimax-memory-efficient \
  --attention-node-id 37
```

Both replacements may be combined in one command. `customize_template.py` changes only the specified nodes, refuses to overwrite the source file, and checks that top-level links, node count, and other node contents remain unchanged.

## Selection principles

- Follow the user's explicit node-type choice.
- If the target custom node is unavailable, select a compatible replacement installed in the user's environment; ask first when availability cannot be confirmed.
- Do not assume that the user's environment has a model, precision, or attention backend merely because the template provides one.
- After replacement, verify that the MODEL chain is complete and that `easy modelLoaderPack` still receives model, CLIP, video VAE, and audio VAE.
- Deleting a node alone leaves broken links. If the user requests removal rather than replacement, reconnect the producer and consumers and update node input/output links; prefer an in-place replacement with the same semantics.
