"""
API routes for ComfyUI-Easy-Media media browser.

Endpoints
---------
GET /easy-media/media/list
    Query params:
        source    – "inputs" | "outputs" | "local" | "checkpoints"
        type      – "all" | "image" | "audio" | "video" | "mod" (default: "all")
        path      – required when source == "local", absolute root folder path
        subfolder – optional relative subfolder to list (default: root)

Response (JSON):
    {
        "items": [
            // directory entry
            { "type": "dir",  "name": str, "path": str },
            // file entry
            { "type": "file", "name": str, "path": str,
              "url": str, "size": int, "mtime": float }
        ]
    }
"""

import asyncio
import json
import math
import os
import traceback
import uuid
from pathlib import Path

import aiohttp
from server import PromptServer
from aiohttp import web
import folder_paths

from .utils.prompt_builder import get_system_prompt_options
from .utils.refmods import list_refmods, refmod_thumbnail
from .utils.llm_api import load_api_key_from_config
from .utils.project_demo import load_project_demo, save_project_demo
from .utils.h3_project import (
    delete_h3_project,
    delete_h3_project_video,
    load_h3_project_data,
    safe_h3_project_name,
    select_h3_project_video,
)
from .utils.models import (
    MissingEasyMediaModelError,
    download_model,
    model_payload,
    get_model_info,
)
from .utils.media import (
    allowed_extensions,
    extract_filename_from_content_disposition,
    is_json_error,
    list_dir_shallow,
    list_recent_media_files,
)
from .modules.asr.subtitle_recognition import (
    MissingSubtitleRecognitionDependenciesError,
    recognize_audio_subtitles,
    subtitle_recognition_options,
    validate_subtitle_recognition_method,
)
from .utils.speech import generate_voxcpm2_speech
from .utils.workflow_submission import register_workflow_routes
from .utils.video import (
    decode_multitrack_preview_frame,
    download_audio_to_temp,
    download_video_to_temp,
    extract_video_audio_to_temp,
    ffprobe_info,
    resolve_segment_audio_path,
    resolve_segment_video_path,
)


_SMART_SPLIT_LOCK = asyncio.Lock()
_SUBTITLE_SPEECH_LOCK = asyncio.Lock()
_PREVIEW_FRAME_LOCK = asyncio.Lock()
_RUNNINGHUB_ACCOUNT_ENDPOINT = "https://www.runninghub.cn/uc/openapi/accountStatus"

register_workflow_routes(
    PromptServer.instance.routes,
    lambda session_id: session_id in PromptServer.instance.sockets,
)


@PromptServer.instance.routes.get("/easy-media/project")
async def handle_h3_project(request: web.Request) -> web.Response:
    project_name = request.rel_url.query.get("project_name", "")
    try:
        return web.json_response(load_h3_project_data(project_name, allow_empty=True))
    except (FileNotFoundError, TypeError, ValueError) as error:
        return web.json_response({"error": str(error)}, status=404)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Failed to load H3 project: {error}"}, status=500)


@PromptServer.instance.routes.get("/easy-media/projects")
async def handle_h3_projects(_request: web.Request) -> web.Response:
    try:
        root = (
            Path(folder_paths.get_output_directory()).resolve()
            / "easy_media"
            / "projects"
        )
        names = {
            path.name
            for path in root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        } if root.is_dir() else set()
        names.add("default")
        projects = ["default", *sorted(name for name in names if name != "default")]
        return web.json_response({"projects": projects})
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Failed to list H3 projects: {error}"}, status=500)


@PromptServer.instance.routes.get("/easy-media/project/demo")
async def handle_get_project_demo(request: web.Request) -> web.Response:
    project_name = request.rel_url.query.get("project_name", "")
    try:
        return web.json_response({"clips": load_project_demo(project_name)})
    except (OSError, ValueError) as error:
        return web.json_response({"error": str(error)}, status=500)


@PromptServer.instance.routes.put("/easy-media/project/demo")
async def handle_put_project_demo(request: web.Request) -> web.Response:
    project_name = request.rel_url.query.get("project_name", "")
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Request must contain a JSON object")
        return web.json_response({"clips": save_project_demo(project_name, payload.get("clips"))})
    except (TypeError, ValueError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except OSError as error:
        return web.json_response({"error": str(error)}, status=500)


@PromptServer.instance.routes.delete("/easy-media/project")
async def handle_delete_h3_project(request: web.Request) -> web.Response:
    project_name = request.rel_url.query.get("project_name", "")
    try:
        safe_name = safe_h3_project_name(project_name)
        deleted = delete_h3_project(safe_name)
        return web.json_response({"project_name": safe_name, "deleted": deleted})
    except (TypeError, ValueError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Failed to delete H3 project: {error}"}, status=500)


@PromptServer.instance.routes.delete("/easy-media/project/video")
async def handle_delete_h3_project_video(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Request must contain a JSON object")
        project_name = payload.get("project_name")
        segment_index = payload.get("segment_index")
        file_path = payload.get("file_path")
        if not isinstance(project_name, str) or not isinstance(file_path, str):
            raise ValueError("project_name and file_path must be strings")
        if type(segment_index) is not int or segment_index < 0:
            raise ValueError("segment_index must be a non-negative integer")
        return web.json_response(delete_h3_project_video(project_name, segment_index, file_path))
    except FileNotFoundError as error:
        return web.json_response({"error": str(error)}, status=404)
    except (TypeError, ValueError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Failed to delete project video: {error}"}, status=500)


@PromptServer.instance.routes.patch("/easy-media/project/video")
async def handle_select_h3_project_video(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Request must contain a JSON object")
        project_name = payload.get("project_name")
        segment_index = payload.get("segment_index")
        file_path = payload.get("file_path")
        if not isinstance(project_name, str) or not isinstance(file_path, str):
            raise ValueError("project_name and file_path must be strings")
        if type(segment_index) is not int or segment_index < 0:
            raise ValueError("segment_index must be a non-negative integer")
        return web.json_response(
            select_h3_project_video(project_name, segment_index, file_path)
        )
    except FileNotFoundError as error:
        return web.json_response({"error": str(error)}, status=404)
    except (TypeError, ValueError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Failed to select project video: {error}"}, status=500)


def _segment_source_audio_window(data: dict, fps: float) -> tuple[float, float]:
    start_frame = data.get("start_frame")
    end_frame = data.get("end_frame")
    if not isinstance(start_frame, (int, float)) or not isinstance(end_frame, (int, float)):
        return 0.0, 0.0
    if not math.isfinite(start_frame) or not math.isfinite(end_frame):
        return 0.0, 0.0
    origin_start_frame = data.get("origin_start_frame")
    if not isinstance(origin_start_frame, (int, float)) or not math.isfinite(origin_start_frame):
        origin_start_frame = start_frame
    source_start = max(0.0, (float(start_frame) - float(origin_start_frame)) / fps)
    duration = max(0.0, (float(end_frame) - float(start_frame)) / fps)
    return source_start, duration


@PromptServer.instance.routes.get("/easy-media/media/list")
async def handle_media_list(request: web.Request) -> web.Response:
    source = request.rel_url.query.get("source", "inputs")
    media_type = request.rel_url.query.get("type", "all")
    local_path = request.rel_url.query.get("path", "")
    subfolder = request.rel_url.query.get("subfolder", "")

    allowed = allowed_extensions(media_type)

    if source == "checkpoints" and media_type == "mod":
        try:
            items = await asyncio.to_thread(list_refmods, subfolder)
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=400)
    elif source == "inputs":
        base = Path(folder_paths.get_input_directory())
        items = list_dir_shallow(base, subfolder, "inputs", allowed)
    elif source == "outputs":
        base = Path(folder_paths.get_output_directory())
        items = list_dir_shallow(base, subfolder, "outputs", allowed)
    elif source == "local":
        if not local_path:
            return web.Response(
                status=400,
                content_type="application/json",
                text=json.dumps({"error": "path parameter is required for local source"}),
            )
        abs_path = os.path.abspath(local_path)
        if not os.path.isdir(abs_path):
            return web.Response(
                status=404,
                content_type="application/json",
                text=json.dumps({"error": "directory not found"}),
            )
        items = list_dir_shallow(Path(abs_path), subfolder, "local", allowed)
    else:
        return web.Response(
            status=400,
            content_type="application/json",
            text=json.dumps({"error": f"unknown source '{source}'"}),
        )

    return web.Response(
        content_type="application/json",
        text=json.dumps({"items": items}),
    )


@PromptServer.instance.routes.get("/easy-media/refmods/preview")
async def handle_refmod_preview(request: web.Request) -> web.StreamResponse:
    try:
        thumbnail = await asyncio.to_thread(refmod_thumbnail, request.rel_url.query.get("path", ""))
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    if thumbnail is None:
        raise web.HTTPNotFound()
    return web.FileResponse(thumbnail, headers={"Cache-Control": "no-cache"})


@PromptServer.instance.routes.get("/easy-media/media/recent")
async def handle_media_recent(request: web.Request) -> web.Response:
    source = request.rel_url.query.get("source", "outputs")
    media_type = request.rel_url.query.get("type", "all")
    subfolder = request.rel_url.query.get("subfolder", "")
    try:
        hours = max(0.0, float(request.rel_url.query.get("hours", "48")))
        limit = max(1, min(1000, int(request.rel_url.query.get("limit", "100"))))
    except (TypeError, ValueError):
        return web.Response(
            status=400,
            content_type="application/json",
            text=json.dumps({"error": "hours and limit must be valid numbers"}),
        )

    allowed = allowed_extensions(media_type)

    if source == "inputs":
        base = Path(folder_paths.get_input_directory())
    elif source == "outputs":
        base = Path(folder_paths.get_output_directory())
    elif source == "temp":
        base = Path(folder_paths.get_temp_directory())
    else:
        return web.Response(
            status=400,
            content_type="application/json",
            text=json.dumps({"error": f"unknown source '{source}'"}),
        )

    items = list_recent_media_files(base, subfolder, source, allowed, hours, limit)
    return web.Response(
        content_type="application/json",
        text=json.dumps({"items": items}),
    )


@PromptServer.instance.routes.post("/easy-media/upload")
async def handle_easy_upload(request: web.Request) -> web.Response:
    """Upload any file to the ComfyUI input directory."""
    reader = await request.multipart()
    field = await reader.next()
    if field is None:
        return web.Response(
            status=400,
            content_type="application/json",
            text=json.dumps({"error": "No file field provided"}),
        )

    original_name = field.filename or f"upload_{uuid.uuid4().hex[:8]}"
    stem = Path(original_name).stem
    ext = Path(original_name).suffix

    input_dir = Path(folder_paths.get_input_directory())
    filename = original_name
    target = input_dir / filename
    if target.exists():
        filename = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
        target = input_dir / filename

    with open(target, "wb") as fp:
        while True:
            chunk = await field.read_chunk()
            if not chunk:
                break
            fp.write(chunk)

    return web.Response(
        content_type="application/json",
        text=json.dumps({"file_name": filename}),
    )


@PromptServer.instance.routes.post("/easy-media/download-url")
async def handle_download_url(request: web.Request) -> web.Response:
    """
    Download a URL and store it in the ComfyUI input directory.

    Response: { source_type: "input", file_name } | { error: "..." }
    """
    try:
        data = await request.json()
    except Exception:
        return web.Response(
            status=400,
            content_type="application/json",
            text=json.dumps({"error": "Invalid JSON body"}),
        )

    url = data.get("url", "")

    try:
        timeout = aiohttp.ClientTimeout(total=20)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url) as resp:

                content = await resp.read()

                # Detect JSON error responses (e.g., {"detail": "Not found"})
                if is_json_error(content):
                    try:
                        err_obj = json.loads(content.decode('utf-8', errors='ignore'))
                        err_msg = err_obj.get('detail') or err_obj.get('error') or err_obj.get('message') or 'Download failed'
                    except Exception:
                        err_msg = 'Download failed (not a file)'
                    return web.Response(
                        status=502,
                        content_type="application/json",
                        text=json.dumps({"error": err_msg}),
                    )

                # Derive filename from Content-Disposition or URL path
                ct = resp.headers.get("Content-Type", "").split(";")[0].strip()
                cd = resp.headers.get("Content-Disposition")
                filename = extract_filename_from_content_disposition(cd)
                if not filename:
                    url_path = url.split("?")[0].rstrip("/")
                    filename = Path(url_path).name

                # Determine extension: use URL extension, or map Content-Type to extension
                ext = Path(filename).suffix.lower()
                if not ext:
                    ext = {
                        "image/jpeg": ".jpg",
                        "image/png": ".png",
                        "image/webp": ".webp",
                        "image/gif": ".gif",
                        "video/mp4": ".mp4",
                        "video/webm": ".webm",
                        "audio/mpeg": ".mp3",
                        "audio/wav": ".wav",
                    }.get(ct, ".bin")
                    filename = f"download_{uuid.uuid4().hex[:8]}{ext}"
                elif ext == ".bin":
                    # Override .bin extension with Content-Type mapping if available
                    mapped_ext = {
                        "image/jpeg": ".jpg",
                        "image/png": ".png",
                        "image/webp": ".webp",
                        "image/gif": ".gif",
                        "video/mp4": ".mp4",
                        "video/webm": ".webm",
                    }.get(ct)
                    if mapped_ext:
                        filename = Path(filename).stem + mapped_ext

                input_dir = Path(folder_paths.get_input_directory())
                target = input_dir / filename
                if target.exists():
                    stem = Path(filename).stem
                    ext = Path(filename).suffix
                    filename = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
                    target = input_dir / filename

                target.write_bytes(content)
        return web.Response(
            content_type="application/json",
            text=json.dumps({"source_type": "input", "file_name": filename}),
        )

    except Exception as exc:
        return web.Response(
            status=500,
            content_type="application/json",
            text=json.dumps({"error": str(exc)}),
        )


@PromptServer.instance.routes.get("/easy-media/prompt/system-prompts")
async def handle_system_prompt_options(request: web.Request) -> web.Response:
    return web.Response(
        content_type="application/json",
        text=json.dumps({
            "items": get_system_prompt_options(),
        }),
    )


@PromptServer.instance.routes.post("/easy-media/prompt-enhancer/runninghub-balance")
async def handle_runninghub_balance(request: web.Request) -> web.Response:
    """Proxy RunningHub balance lookup so the widget is not blocked by browser CORS."""
    try:
        try:
            data = await request.json()
        except Exception as error:
            raise ValueError("Invalid JSON body") from error
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")

        explicit_api_key = data.get("api_key", "")
        if explicit_api_key is not None and not isinstance(explicit_api_key, str):
            raise ValueError("api_key must be a string")
        api_key = str(explicit_api_key or "").strip()
        if not api_key:
            api_key = load_api_key_from_config("RUNNINGHUB_API_KEY")
        if not api_key:
            api_key = os.getenv("RUNNINGHUB_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "RunningHub API key is required in the node, config.yaml, or RUNNINGHUB_API_KEY."
            )

        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                _RUNNINGHUB_ACCOUNT_ENDPOINT,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"apikey": api_key},
            ) as response:
                try:
                    payload = await response.json(content_type=None)
                except (aiohttp.ContentTypeError, json.JSONDecodeError) as error:
                    raise RuntimeError("RunningHub returned an invalid account response.") from error
                if response.status >= 400:
                    message = payload.get("msg") if isinstance(payload, dict) else None
                    raise RuntimeError(message or f"RunningHub account request failed ({response.status}).")

        if not isinstance(payload, dict) or payload.get("code") != 0:
            message = payload.get("msg") if isinstance(payload, dict) else None
            raise RuntimeError(message or "RunningHub account request failed.")
        account = payload.get("data")
        if not isinstance(account, dict):
            raise RuntimeError("RunningHub account response did not contain account data.")
        try:
            amount = float(account.get("remainMoney"))
        except (TypeError, ValueError) as error:
            raise RuntimeError("RunningHub account response did not contain a valid balance.") from error
        if not math.isfinite(amount):
            raise RuntimeError("RunningHub account response did not contain a finite balance.")
        currency = account.get("currency")
        return web.json_response({
            "amount": amount,
            "currency": currency if isinstance(currency, str) else "CNY",
        })
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as error:
        return web.json_response({"error": str(error)}, status=502)


@PromptServer.instance.routes.post("/easy-media/models/download")
async def handle_model_download(request: web.Request) -> web.Response:
    try:
        try:
            data = await request.json()
        except Exception as error:
            raise ValueError("Invalid JSON body") from error
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        model_name = data.get("model_name")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("model_name is required")

        model = get_model_info(model_name)
        path = await download_model(model.name)
        return web.json_response({
            "ok": True,
            "model": model_payload(model),
            "path": str(path),
        })
    except TimeoutError as error:
        return web.json_response({"error": str(error)}, status=504)
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    except aiohttp.ClientError as error:
        return web.json_response({"error": f"Automatic download failed: {error}"}, status=502)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Automatic download failed: {error}"}, status=500)


@PromptServer.instance.routes.post("/easy-media/video/source-fps")
async def handle_video_source_fps(request: web.Request) -> web.Response:
    """Read a source video's frame rate for the native preview fast path."""
    temp_path: Path | None = None
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        if data.get("source_type") == "url":
            url = data.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError("url is required for URL video segments")
            temp_path = await download_video_to_temp(url)
            video_path = temp_path
        else:
            video_path = resolve_segment_video_path(data)
        async with _PREVIEW_FRAME_LOCK:
            info = await asyncio.to_thread(ffprobe_info, str(video_path))
        fps = info.get("fps")
        if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Unable to read source video frame rate")
        return web.json_response({"fps": fps})
    except (ValueError, FileNotFoundError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Video frame rate probe failed: {error}"}, status=500)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as error:
                print(f"[Easy Media] Failed to remove frame rate probe temporary video: {error}")


@PromptServer.instance.routes.post("/easy-media/video/preview-frame")
async def handle_video_preview_frame(request: web.Request) -> web.Response:
    """Serve a paused timeline frame with the same sampling as task output."""
    temp_path: Path | None = None
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        frame = data.get("frame")
        fps = data.get("fps")
        if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
            raise ValueError("frame must be a nonnegative integer")
        if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive finite number")
        reference_base = None
        if "reference_base_fps" in data or "reference_base_frame" in data:
            base_fps = data.get("reference_base_fps")
            base_frame = data.get("reference_base_frame")
            if type(base_fps) not in (int, float) or not math.isfinite(base_fps) or base_fps < 1:
                raise ValueError("reference_base_fps must be finite and at least 1")
            if type(base_frame) is not int or base_frame < 0:
                raise ValueError("reference_base_frame must be a nonnegative integer")
            reference_base = (float(base_fps), base_frame)
        if data.get("source_type") == "url":
            url = data.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError("url is required for URL video segments")
            temp_path = await download_video_to_temp(url)
            video_path = temp_path
        else:
            video_path = resolve_segment_video_path(data)
        async with _PREVIEW_FRAME_LOCK:
            image = await asyncio.to_thread(
                decode_multitrack_preview_frame, video_path, frame, float(fps),
                reference_sampling=data.get("reference_sampling") is True,
                reference_base=reference_base,
            )
        return web.Response(body=image, content_type="image/jpeg")
    except (ValueError, FileNotFoundError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Video preview failed: {error}"}, status=500)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as error:
                print(f"[Easy Media] Failed to remove preview temporary video: {error}")


@PromptServer.instance.routes.post("/easy-media/video/smart-split")
async def handle_video_smart_split(request: web.Request) -> web.Response:
    """Run OmniShotCut for one video and return its detected frame ranges."""
    temp_path: Path | None = None
    try:
        try:
            data = await request.json()
        except Exception as error:
            raise ValueError("Invalid JSON body") from error
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        fps = data.get("fps")
        if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive finite number")
        if data.get("source_type") == "url":
            url = data.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError("url is required for URL video segments")
            temp_path = await download_video_to_temp(url)
            video_path = temp_path
        else:
            video_path = resolve_segment_video_path(data)

        from .modules.omnishotcut import detect_shots

        async with _SMART_SPLIT_LOCK:
            ranges = await asyncio.to_thread(detect_shots, video_path, float(fps), mode="clean_shot")
        return web.json_response({"ranges": ranges})
    except MissingEasyMediaModelError as error:
        return web.json_response({
            "error": str(error),
            "model_missing": model_payload(error.model),
        }, status=428)
    except (ValueError, FileNotFoundError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"OmniShotCut detection failed: {error}"}, status=500)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as error:
                print(f"[Easy Media] Failed to remove OmniShotCut temporary video: {error}")


@PromptServer.instance.routes.post("/easy-media/subtitles/recognize")
async def handle_subtitle_recognition(request: web.Request) -> web.Response:
    """Run ASR for one video/audio segment and return subtitle segments."""
    source_temp_path: Path | None = None
    extracted_audio_path: Path | None = None
    try:
        try:
            data = await request.json()
        except Exception as error:
            raise ValueError("Invalid JSON body") from error
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        fps = data.get("fps")
        if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive finite number")

        method = validate_subtitle_recognition_method(
            str(data.get("method", "qwen3-asr"))
        )
        max_sentence_length, unload_model = subtitle_recognition_options(data)
        media_type = data.get("media_type")
        source_type = data.get("source_type")
        if source_type == "url":
            url = data.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError("url is required for URL media segments")
            if media_type == "video":
                source_temp_path = await download_video_to_temp(url)
                media_path = source_temp_path
            elif media_type == "audio":
                source_temp_path = await download_audio_to_temp(url)
                media_path = source_temp_path
            else:
                raise ValueError("media_type must be video or audio")
        elif media_type == "video":
            media_path = resolve_segment_video_path(data)
        elif media_type == "audio":
            media_path = resolve_segment_audio_path(data)
        else:
            raise ValueError("media_type must be video or audio")

        source_start, source_duration = _segment_source_audio_window(data, float(fps))
        if media_type == "video" or source_start > 0 or source_duration > 0:
            extracted_audio_path = extract_video_audio_to_temp(
                media_path,
                start_time=source_start,
                duration=source_duration,
            )
            audio_path = extracted_audio_path
        else:
            audio_path = media_path

        segments = await asyncio.to_thread(
            recognize_audio_subtitles,
            audio_path,
            method,
            max_sentence_length,
            unload_model,
        )
        return web.json_response({"segments": segments})
    except MissingSubtitleRecognitionDependenciesError as error:
        return web.json_response({
            "error": str(error),
            "missing_dependencies": error.dependencies,
        }, status=424)
    except MissingEasyMediaModelError as error:
        return web.json_response({
            "error": str(error),
            "model_missing": model_payload(error.model),
        }, status=428)
    except (ValueError, FileNotFoundError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Subtitle recognition failed: {error}"}, status=500)
    finally:
        for path in (source_temp_path, extracted_audio_path):
            if path is None:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                print(f"[Easy Media] Failed to remove subtitle recognition temporary file: {error}")


@PromptServer.instance.routes.post("/easy-media/subtitles/speech")
async def handle_subtitle_speech(request: web.Request) -> web.Response:
    """Generate speech audio for a subtitle segment."""
    try:
        try:
            data = await request.json()
        except Exception as error:
            raise ValueError("Invalid JSON body") from error
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")

        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text is required")
        model = data.get("model", "VoxCPM2")
        if model != "VoxCPM2":
            raise ValueError(f"unsupported speech model: {model}")
        prompt = data.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        cfg = data.get("cfg", 2.0)
        if not isinstance(cfg, (int, float)) or not math.isfinite(cfg):
            raise ValueError("cfg must be a finite number")
        steps = data.get("steps", 10)
        if not isinstance(steps, (int, float)) or not math.isfinite(steps):
            raise ValueError("steps must be a finite number")

        reference_audio_path = None
        raw_reference_audio_path = data.get("reference_audio_path")
        if isinstance(raw_reference_audio_path, str) and raw_reference_audio_path:
            reference_audio_path = resolve_segment_audio_path({
                "source_type": data.get("reference_audio_source_type", "input"),
                "file_path": raw_reference_audio_path,
                "local_path": raw_reference_audio_path,
            })

        async with _SUBTITLE_SPEECH_LOCK:
            result = await asyncio.to_thread(
                generate_voxcpm2_speech,
                text=text.strip(),
                prompt=prompt,
                cfg=float(cfg),
                steps=int(steps),
                reference_audio_path=reference_audio_path,
            )

        return web.json_response({
            "file_path": result.file_path,
            "absolute_path": result.absolute_path,
            "source_type": result.source_type,
            "duration": result.duration,
            "message": f"Audio generated and saved to {result.absolute_path}",
        })
    except MissingEasyMediaModelError as error:
        return web.json_response({
            "error": str(error),
            "model_missing": model_payload(error.model),
        }, status=428)
    except RuntimeError as error:
        message = str(error)
        status = 424 if "Missing Python dependencies" in message else 500
        return web.json_response({"error": message}, status=status)
    except (ValueError, FileNotFoundError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": f"Subtitle speech generation failed: {error}"}, status=500)


@PromptServer.instance.routes.post("/easy-media/face-beauty/prepare")
async def prepare_face_beauty(request: web.Request) -> web.Response:
    from .utils.face_beautify import load_beauty_source, detect_face, beauty_preview, parse_beauty_preset

    try:
        body = await request.json()
        settings = parse_beauty_preset(body)
        if not settings["source"]:
            raise ValueError("Select an image first.")

        def prepare() -> dict:
            frame = load_beauty_source(settings["source"])[0]
            return beauty_preview(frame, detect_face(frame))

        # Async preparation and synchronous node execution use the same downloader.
        await download_model("face-landmarker")
        return web.json_response(await asyncio.to_thread(prepare))
    except MissingEasyMediaModelError as error:
        return web.json_response({"error": str(error), "model": model_payload(error.model)}, status=409)
    except (ValueError, TypeError) as error:
        return web.json_response({"error": str(error)}, status=400)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": str(error)}, status=500)


@PromptServer.instance.routes.get("/easy-media/tela/status")
async def tela_status(request: web.Request) -> web.Response:
    from .utils.tela_sdk.control import status

    try:
        return web.json_response(await asyncio.to_thread(status), headers={"Cache-Control": "no-store"})
    except (ValueError, OSError, RuntimeError) as exc:
        return web.json_response({"error": str(exc)}, status=400)


@PromptServer.instance.routes.post("/easy-media/tela/control")
async def tela_control(request: web.Request) -> web.Response:
    from .utils.tela_sdk.control import control

    if request.content_type != "application/json":
        raise web.HTTPUnsupportedMediaType()
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Tela 参数无效")
        result = await asyncio.to_thread(control, data.get("action"), data)
        return web.json_response(result)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError) as exc:
        return web.json_response({"error": str(exc)}, status=400)
