import os
import server
import yaml
import nodes as _nodes

from typing_extensions import override
from comfy_api.latest import ComfyAPI, ComfyExtension, io
from aiohttp import web
from .nodes import *
from .nodes.basic import migrate_multitrack_prompt_enhancer_inputs
from .routes import *
from .utils.bernini_s2v_model_patch import apply_bernini_s2v_model_patches

apply_bernini_s2v_model_patches()

# Define the path
root_path = os.path.dirname(__file__)
project_name = os.path.basename(root_path)

web_default_version = 'release'
data = None
config_path = os.path.join(root_path, "config.yaml")
if os.path.isfile(config_path):
    with open(config_path, 'r') as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    if data and "WEB_VERSION" in data:
        dist_path = f"dist/{data['WEB_VERSION']}"
    else:
        dist_path = f"dist/{web_default_version}"
else:
    dist_path = f"dist/{web_default_version}"

web_version = data.get("WEB_VERSION", web_default_version) if data else web_default_version
if not os.path.exists(os.path.join(root_path, dist_path)):
    print(f"web root {web_version} not found, using default")
    dist_path = f"dist/{web_default_version}"
    
dist_path = os.path.join(root_path, dist_path)
if os.path.exists(dist_path):
    # Add the routes for the extension
    server.PromptServer.instance.app.add_routes([
        web.static(f"/{project_name}/", dist_path),
    ])

    _nodes.EXTENSION_WEB_DIRS[project_name] = dist_path
else:
    print(f"Warning: Dist directory not found for {project_name}. Frontend assets will not be served.")

# Register extension
class EasyMediaExtension(ComfyExtension):
    @override
    async def on_load(self) -> None:
        server.PromptServer.instance.add_on_prompt_handler(migrate_multitrack_prompt_enhancer_inputs)
        widget_ids = ["project_name", "segment_start_number", "segment_count", "project_save"]
        await ComfyAPI().node_replacement.register(io.NodeReplace(
            new_node_id=EasySaveVideosToProject.define_schema().node_id,
            old_node_id="easy overwriteProjectVideos",
            old_widget_ids=widget_ids,
            input_mapping=[{"new_id": name, "old_id": name} for name in ("video", "latent", *widget_ids)],
        ))

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        nodes = [
            # TimelineEditor
            TimelineEditor,
            TimelineInfoOutput,
            TimelineSegmentOutput,
            TimelineSegmentCount,
            # MultiTrack
            MultiTrackEditor,
            MultiImagesLoader,
            MultiTrackTaskOutput,
            MultiTrackPromptEnhancer,
            MultiTrackCustomClipGenerate,
            MultiTrackPromptEnhanceToProject,
            MultiTrackPromptEnhanceToProjectApply,
            MultiTrackPromptEnhancerImageListBridge,
            MultiTrackInfoOutput,
            MultiTrackAudioOutput,
            # Subtitle
            MultiTrackAddSubtitleToVideo,
            RecognizeSubtitle,
            AddSubtitleToVideo,
            # Image
            EasyFaceBeautify,
            EasyFaceBeautifyStatic,
            MakeRefsCompositeBySam3,
            ImageIndexesToIntList,
            # Audio
            EasyAudioMerge,
            EasyMinimaxH3AudioLock,
            # Video
            PanoramaToVideo,
            StreetViewToVideo,
            EasySaveVideo,
            EasyCompareVideos,
            EasyGetAudioFromVideo,
            EasyMergeVideos,
            EasyMergeVideosFromPaths,
            EasyRTXVideoSuperResolution,
            NvidiaVFGFrameInterpolation,
            # Split
            SplitImages,
            SplitAudios,
            SplitVideos,
            # Make List
            MakeImageList,
            MakeAudioList,
            MakeVideoList,
            # Common
            EasyModelLoaderPack,
            EasyTAELoader,
            MatchLine,
            APIWorkflowGate,
            # MiniMax
            EasyMiniMaxH3MediaToRefs,
            EasyMiniMaxSaveH3RefMods,
            EasyMiniMaxH3MotionContextHard,
            EasyMiniMaxH3ContextSwap,
            EasyMiniMaxH3HiResContinuity,
            EasyH3MotionContextLatentTrim,
            EasyH3ProjectContextLatentLoad,
            EasyH3ConditioningCache,
            EasyH3SegmentSamplingStart,
            EasyH3SamplingPreviewSampler,
            EasyMiniMaxH3LatentUpscaler,
            EasyMiniMaxH3SelfLiftSampler,
            EasyH3SegmentSaveEnd,
            EasyH3ContextMediaTrim,
            EasyH3PassthroughVideo,
            EasyH3AudioContextLatent,
            EasyH3LockedAudioDurationAlign,
            EasyH3LockedAudioSelect,
            EasyH3JointProxyDecode,
            EasyH3ProjectArtifact,
            EasyTelaLoader,
            EasyTelaLoraLoader,
            EasyTelaTask,
            EasyTelaRender,
            EasyTelaRelease,
            EasyTelaArtifact,
            EasyH3ProjectStaticPrepare,
            EasyH3ProjectContextWindows,
            EasyH3FirstPassCheckpoint,
            EasyH3ContextPrompt,
            EasyH3ContextSampleSpan,
            EasyH3FirstVideoToken,
            EasyH3ContextDetail,
            EasyH3WindowConditioning,
            EasyMultiTrackProject,
            EasyMultiTrackProjectVideoCombine,
            EasyGetVideosFromProject,
            EasySaveVideosToProject,
            EasyMiniMaxH3ToVideo,
            EasyMinimaxPromptOverride,
            EasyMiniMaxH3ReferenceToVideoBridge,
            EasyCodecOPSDRef2VAEncode,
            EasyRemoveH3MotionContextLatent,
            # Wan
            BerniniModelPatch,
            EasyBerniniS2VConditioning,
            # LTXV
            LTXMultiTrackEncode,
            LTXI2VInplaceAndUpsample,
            LTXSamplerSimple,
            LTXVAddGuidesFromBatchIndexes,
            LTXVMakeRefVideo,
        ]
        try:
            from comfy_extras.nodes_bernini import BerniniConditioning as CoreBerniniConditioning
        except ImportError:
            nodes.extend([BerniniConditioning])
        nodes.extend(get_minimax_h3_fallback_nodes())
        return nodes
async def comfy_entrypoint() -> EasyMediaExtension:
    return EasyMediaExtension()
