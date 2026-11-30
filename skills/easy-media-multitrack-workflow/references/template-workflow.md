# v1.3.0 Workflow Template and Node Replacement

The template asset is `assets/templates/v1.3.0-blank-workflow.json`. It preserves the complete v1.3.0 node graph, links, groups, and layout, and is used when the user explicitly requests a new workflow or has no editable workflow.

Template validation information: ComfyUI workflow version `0.4`, 21 nodes, 26 links, SHA-256 `6ac8498b5a60689f1919387cec960550bdadb4d9bc9459f4be264cfc3c52a470`.

## Generate from the blank template

The template's task and video tracks are both empty. Use it only when SKILL.md selects the blank-template path; write complete target TRACK_DATA with `patch_workflow.py` rather than modifying the template asset directly. The existing-workflow path must not overwrite the user's file with this template.

If no model-node replacement is needed, apply the MultiTrack plan directly to the template:

```bash
python3 scripts/patch_workflow.py apply \
  assets/templates/v1.3.0-blank-workflow.json \
  --plan PLAN.json \
  --output NEW-WORKFLOW.json \
  --write
```

When replacing the loader or attention backend for the user's environment, create a customized template first and then apply the MultiTrack plan.

## Replace the model loader

The template's primary model chain is:

```text
MiniMaxH3HybridLoader (11)
→ ModelAttentionBackend (13)
→ LoraLoaderModelOnly (6)
→ ModelPreviewOverrideKJ (21)
→ easy modelLoaderPack (16)
→ easy multitrackProject.model_loader (15)
```

When `MiniMaxH3HybridLoader` is unavailable, the user explicitly does not want it, or the user requests ComfyUI's default loader, replace node 11 in place with `UNETLoader`. Preserve the node ID, position, and existing MODEL output links. The model filename must come from the user's explicit instruction or the models available in the current ComfyUI environment; do not blindly use the filename from the template's second-stage node 19.

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --replace-loader \
  --loader-node-id 11 \
  --unet-name minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --weight-dtype default
```

`UNETLoader` must still be combined with the subsequent VAE, CLIP, and `easy modelLoaderPack` nodes to form `FAST_MODEL_LOADER`; do not connect MODEL directly to the MultiTrack Project's `model_loader`.

## Replace the attention backend

`PathchSageAttentionKJ` and `MiniMaxH3MemoryEfficientSageAttentionPatch` both accept and output MODEL, so either can replace node 13 in place while preserving input link 51 and output link 56.

Use the general Sage Attention backend:

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --attention-backend pathch-sage \
  --attention-node-id 13 \
  --sage-attention auto
```

Use the MiniMax H3 memory-efficient patch:

```bash
python3 scripts/customize_template.py SOURCE.json \
  --output CUSTOMIZED.json \
  --attention-backend minimax-memory-efficient \
  --attention-node-id 13
```

Both replacements may be combined in one command. `customize_template.py` changes only the specified nodes, refuses to overwrite the source file, and checks that top-level links, node count, and other node contents remain unchanged.

## Selection principles

- Follow the user's explicit node-type choice.
- If the target custom node is unavailable, select a compatible replacement installed in the user's environment; ask first when availability cannot be confirmed.
- Do not assume that the user's environment has a model, precision, or attention backend merely because the template provides one.
- After replacement, verify that the MODEL chain is complete and that `easy modelLoaderPack` still receives model, CLIP, video VAE, and audio VAE.
- Deleting a node alone leaves broken links. If the user requests removal rather than replacement, reconnect the producer and consumers and update node input/output links; prefer an in-place replacement with the same semantics.
