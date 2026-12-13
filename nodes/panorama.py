from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from contextvars import copy_context

import torch
from typing_extensions import TypedDict, Unpack
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar
from comfy_api.latest import io

from ..utils.panorama import collect_frames, render_panorama_frames
from ..utils.street_capture import capture_turn


class VideoSettings(TypedDict):
    width: int
    height: int
    fps: int
    seconds: int


class CameraSettings(VideoSettings):
    direction: str
    start_yaw: float
    pitch: float
    hfov: float


def _video_inputs(min_width: int = 64, min_height: int = 64) -> list[io.Input]:
    return [
        io.Int.Input("width", default=1920, min=min_width, max=4096, step=2),
        io.Int.Input("height", default=1080, min=min_height, max=4096, step=2),
        io.Int.Input("seconds", default=10, min=1, max=120),
        io.Int.Input("fps", default=30, min=1, max=120),
    ]


def _camera_inputs() -> list[io.Input]:
    return [
        io.Combo.Input("direction", default="clockwise", options=["clockwise", "counterclockwise"]),
        io.Float.Input("start_yaw", default=0, min=-180, max=180, step=1, tooltip="Degrees from the image center."),
        io.Float.Input("pitch", default=0, min=-90, max=90, step=1),
        io.Float.Input("hfov", default=90, min=30, max=120, step=1, tooltip="Horizontal field of view in degrees."),
    ]


def _progress(count: int) -> Callable[[int], None]:
    bar = ProgressBar(count)

    def progress(frame: int) -> None:
        throw_exception_if_processing_interrupted()
        bar.update_absolute(frame)

    return progress


def _capture(location: str, radius: int, camera: VideoSettings) -> tuple[torch.Tensor, float]:
    width, height, fps = camera["width"], camera["height"], camera["fps"]
    count = fps * camera["seconds"]
    with capture_turn(
        location, radius, width, height, count, direction="clockwise", start_yaw=0.0,
        pitch=0.0, hfov=90.0, check=throw_exception_if_processing_interrupted,
    ) as frames:
        images = collect_frames(frames, count, width, height, _progress(count))
        return images, float(fps)


class PanoramaToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy panoramaToVideo", display_name="Panorama to 360° Frames",
            category="EasyUse/Video",
            description="Pan once around a single 2:1 panorama. Connect IMAGE and fps to Create Video after processing.",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("projection", default="cylindrical", options=["cylindrical", "equirectangular"]),
                *_video_inputs(),
                *_camera_inputs(),
            ],
            outputs=[io.Image.Output("IMAGE"), io.Float.Output("fps")],
        )

    @classmethod
    def execute(cls, image: torch.Tensor, projection: str, **camera: Unpack[CameraSettings]) -> io.NodeOutput:
        progress = _progress(camera["fps"] * camera["seconds"])
        images = render_panorama_frames(image, projection=projection, progress=progress, **camera)
        return io.NodeOutput(images, float(camera["fps"]))


class StreetViewToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="easy streetViewToVideo", display_name="Google Street View to 360° Frames",
            category="EasyUse/Video",
            description="Select a map location to preview Street View. Queue to capture a full turn in Chromium.",
            inputs=[
                io.Custom(io_type="EASY_STREET_VIEW").Input("location"),
                io.Int.Input("radius", default=50, min=1, max=5000, tooltip="Maximum distance in meters."),
                *_video_inputs(min_width=640, min_height=360),
            ],
            outputs=[io.Image.Output("IMAGE"), io.Float.Output("fps")],
        )

    @classmethod
    def execute(cls, location: str, radius: int, **camera: Unpack[VideoSettings]) -> io.NodeOutput:
        # ComfyUI may run the node inside an event loop. Playwright sync needs an isolated thread.
        with ThreadPoolExecutor(max_workers=1) as pool:
            return io.NodeOutput(*pool.submit(copy_context().run, _capture, location, radius, camera).result())
