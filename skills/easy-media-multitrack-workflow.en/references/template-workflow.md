# v1.4.0 Workflow Template and Node Replacement

The template asset is at `assets/templates/v1.4.0-blank-workflow.json`. It preserves the complete v1.4.0 nodes, links, groups and layout. It is used when the user explicitly asks for a "new workflow" or when no editable workflow is provided.

Template verification info: ComfyUI workflow version `0.4`, 21 nodes, 26 links, SHA-256 `d037220508f647a8241875691f13119a79c17b588d38134d20d5258a5d51e3f2`.

Editor 14 defaults to 16:9 at 1 MP (1376 × 768). Project 15 now defaults to `single`, `upscale_by: 1.4`, `enabled_tiling: "false"` and `ref2va_mode: "auto"`. The Project example also uses 1.4 for Dual sampling. Check bypassed nodes before relying on a second model or custom sampler.

## Generating from the Blank Template

The template's task and video tracks are both empty. Use this only when SKILL.md selects the "blank-template generation" path. Write the complete target TRACK_DATA through `patch_workflow.py`; do not modify the template asset directly. The existing-workflow path must never use this template to overwrite the user's file.

If no model node needs to be replaced, apply the multitrack plan directly to the template:

```bash
python3 scripts/patch_workflow.py apply \
  assets/templates/v1.4.0-blank-workflow.json \
  --plan PLAN.json \
  --output NEW-WORKFLOW.json \
  --write
```

If the loader or attention backend must be replaced for the user's environment, first generate a customized template, then apply the multitrack plan.

## Model Loader Replacement

The template's main model chain is:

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

Node 43 loads the B25–49 hybrid UNet. Node 37 also feeds the bypassed second-stage branch through LoRA 44 and pack 39. To change the shared model, choose an available UNet or a filename specified by the user.

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --replace-loader \
  --loader-node-id 43 \
  --unet-name minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors \
  --weight-dtype default
```

`UNETLoader` still needs the subsequent VAE and CLIP nodes and `easy modelLoaderPack` to form a `FAST_MODEL_LOADER`. Do not connect MODEL directly to the MultiTrack Project's `model_loader`.

## Attention Backend Replacement

`PathchSageAttentionKJ` and `MiniMaxH3MemoryEfficientSageAttentionPatch` both accept and output MODEL, so either one can replace node 37 in place, keeping input link 82 and output links 84 and 85.

Generic Sage Attention:

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --attention-backend pathch-sage \
  --attention-node-id 37 \
  --sage-attention auto
```

MiniMax H3 memory-saving patch:

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --attention-backend minimax-memory-efficient \
  --attention-node-id 37
```

The two replacements can be combined in a single command. `customize_template.py` changes only the specified node, refuses to overwrite the source file, and checks that top-level links, the node count and the other nodes' content remain unchanged.

## Selection Principles

- When the user explicitly names a node type, follow the user's choice.
- If the target custom node is missing, choose an installed, compatible substitute from the user's environment. If you cannot confirm an available node, ask first.
- Do not assume the user's environment has a model, precision or attention backend just because the template provides one.
- After a replacement, check that the MODEL chain is complete and that `easy modelLoaderPack` still receives model, clip, video VAE and audio VAE.
- Simply deleting a node leaves a broken link. If the user asks to remove rather than replace a node, you must reconnect the producer and consumer and update the node input/output links to match. Prefer an in-place replacement with the same semantics.
