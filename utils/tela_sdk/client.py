from __future__ import annotations

import http.client
import json
import logging
import re
import time
from contextlib import contextmanager
from typing import BinaryIO, Callable, Iterator
from urllib.parse import urlsplit

from packaging.version import InvalidVersion, Version

from .profiles import api_key

MIN_VERSION = Version("0.5.23")
PREVIEW_VERSION = Version("0.5.26")
MAGI_PREVIEW_VERSION = Version("0.6.4")
MAX_PREVIEW_BYTES = 4 * 1024 * 1024
PreviewCallback = Callable[[bytes, int, int], None]
log = logging.getLogger("easy_media.tela")


def supports_version(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return Version(value) >= MIN_VERSION
    except InvalidVersion:
        return False


class TelaError(RuntimeError):
    pass


class HTTPError(TelaError):
    def __init__(self, status: int, endpoint: str, detail: str = "") -> None:
        self.status = status
        super().__init__(f"{endpoint} HTTP {status}" + (f" — {detail}" if detail else ""))


def _error_detail(response: http.client.HTTPResponse, key: str) -> str:
    try:
        error = json.loads(response.read(8192))["error"]
    except (ValueError, TypeError, KeyError, OSError, http.client.HTTPException):
        return "未收到有效的 Tela 错误详情"
    return _safe_error_detail(error, key)


def _safe_error_detail(error: object, key: str) -> str:
    if isinstance(error, dict):
        fields = [error.get(k) for k in ("param", "code", "message")]
    else:
        fields = [error]
    detail = " | ".join(v for v in fields if isinstance(v, str) and v)
    if key:
        detail = detail.replace(key, "***")
    detail = re.sub(r"data:[^,\s]+;base64,[A-Za-z0-9+/=]+", "[media]", detail)
    return " ".join(detail.split())[:512]


class Client:
    def __init__(self, profile: dict) -> None:
        self.profile = profile
        self.endpoint = profile["endpoint"]
        self.key = api_key(profile)
        self.timeout = profile["request_timeout_s"]
        self.server_version: Version | None = None

    @contextmanager
    def stream(
        self, method: str, path: str, data: dict | None = None, timeout: float | None = None
    ) -> Iterator[http.client.HTTPResponse]:
        url = urlsplit(self.endpoint)
        transport = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = transport(url.hostname, url.port, timeout=min(self.timeout, timeout or self.timeout))
        headers = {}
        if self.key and (path.startswith("/v1/") or path == "/free"):
            headers["Authorization"] = "Bearer " + self.key
        if data is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(data, allow_nan=False).encode()
        try:
            conn.request(method, path, body=data, headers=headers)
            with conn.getresponse() as response:
                if not 200 <= response.status < 300:
                    detail = _error_detail(response, self.key) if method == "POST" and response.status < 500 else ""
                    raise HTTPError(response.status, self.endpoint, detail)
                yield response
        except (OSError, http.client.HTTPException) as exc:
            raise TelaError(f"{self.endpoint} {method} {path} 连接异常 ({type(exc).__name__})") from None
        finally:
            conn.close()

    def get(self, path: str, timeout: float | None = None) -> dict:
        with self.stream("GET", path, timeout=timeout) as response:
            try:
                body = json.load(response)
            except ValueError:
                raise TelaError(f"{self.endpoint} {path} 返回无效 JSON") from None
        if not isinstance(body, dict):
            raise TelaError(f"{self.endpoint} {path} 返回无效数据")
        return body

    def check(self, timeout: float | None = None) -> dict:
        if self.get("/readyz", timeout).get("ready") is not True:
            raise TelaError(f"{self.endpoint} Tela 尚未就绪")
        health = self.get("/health", timeout)
        if not supports_version(health.get("version")) or not health.get("ready"):
            raise TelaError(f"{self.endpoint} 需要就绪的 Tela >= {MIN_VERSION} 服务，请检查版本和端口")
        self.server_version = Version(health["version"])
        return health

    def supports_preview(self, family: str | None) -> bool:
        minimum = MAGI_PREVIEW_VERSION if family == "magi" else PREVIEW_VERSION
        return self.server_version is not None and self.server_version >= minimum

    def submit(self, payload: dict) -> str:
        try:
            with self.stream("POST", "/v1/videos", payload) as response:
                job = json.load(response)
                if isinstance(job, dict) and re.fullmatch(r"vid_[A-Za-z0-9_-]{1,128}", str(job.get("id"))):
                    return job["id"]
        except HTTPError as exc:
            if 400 <= exc.status < 500:
                raise TelaError(f"Tela 拒绝提交 ({exc})，请检查模型、权限和任务参数") from None
        except (TelaError, ValueError):
            pass
        raise TelaError("Tela 提交结果未知，未重试。请先核对服务端任务列表")

    def delete(self, job_id: str) -> None:
        try:
            with self.stream("DELETE", f"/v1/videos/{job_id}"):
                pass
        except HTTPError as exc:
            if exc.status != 404:
                raise

    def _preview(
        self, job_id: str, sequence: int, progress: int, publish: PreviewCallback,
        previous: tuple[int, int],
    ) -> tuple[int, int] | None:
        try:
            with self.stream("GET", f"/v1/videos/{job_id}/preview", timeout=1.0) as response:
                headers = response.headers
                if headers.get_content_type() != "image/png":
                    raise TelaError("预览格式不是 PNG")
                # The server can replace its latest frame between the two GETs.
                seq = int(headers.get("X-Tela-Preview-Seq", sequence))
                step = int(headers.get("X-Tela-Preview-Step", ""))
                steps = int(headers.get("X-Tela-Preview-Steps", ""))
                # Compare raw steps before mapping the zero-based final decode to the last step.
                identity = (seq, step)
                if seq < sequence or identity <= previous:
                    return None
                if steps <= 0 or not 0 <= step <= steps:
                    raise TelaError("预览序号或步数无效")
                png = response.read(MAX_PREVIEW_BYTES + 1)
                if len(png) > MAX_PREVIEW_BYTES:
                    raise TelaError("预览图片过大")
            # v0.5.26's final decode event reuses the zero-initialized step.
            if (progress >= 95 and step == 0) or step == steps:
                step = steps - 1
            log.info("Tela %s preview seq=%d step=%d/%d progress=%d%%", job_id, seq, step + 1, steps, progress)
            publish(png, step, steps)
            log.debug("Tela %s preview callback completed seq=%d", job_id, seq)
            return identity
        except HTTPError as exc:
            # The frame is discarded as soon as the job finishes.
            if exc.status != 404:
                log.warning("Tela %s 预览请求失败 (%s)", job_id, exc)
        except Exception as exc:  # Optional preview decoding/transport must not abort the video job.
            log.warning("Tela %s 跳过异常预览 (%s)", job_id, type(exc).__name__)
        return None

    def wait(
        self, job_id: str, deadline: float, interrupt: Callable[[], None], progress: Callable[[int], None],
        preview: PreviewCallback | None = None,
    ) -> None:
        previous = (0, -1)
        last_preview_check = -1
        published = 0
        highest_reported = 0
        last_progress = -1
        while True:
            interrupt()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TelaError("等待视频超时")
            job = self.get(f"/v1/videos/{job_id}", remaining)
            if job.get("id") != job_id:
                raise TelaError("轮询任务编号不匹配")
            status = job.get("status")
            if status == "completed":
                if preview is not None and published <= 1:
                    log.warning("Tela %s 预览更新 %d 次，服务端最高序号 %d，已处理序号 %d",
                                job_id, published, highest_reported, previous[0])
                progress(100)
                return
            if status not in ("in_progress", "queued"):
                detail = _safe_error_detail(job.get("error"), self.key)
                state = status if isinstance(status, str) and re.fullmatch(r"[a-z_]{1,32}", status) else "unknown"
                raise TelaError(f"视频任务状态 {state}，{detail or '服务端未返回错误详情，请查看 Tela 日志'}")
            value = job.get("progress", 0)
            if not isinstance(value, (float, int)) or not 0 <= value <= 100:
                raise TelaError("轮询任务进度无效")
            current = min(99, int(value))
            if current != last_progress:
                progress(current)
                last_progress = current
            live = preview is not None and status == "in_progress"
            sequence = job.get("preview_seq")
            remaining = deadline - time.monotonic()
            if live and job.get("preview_available") is True and remaining > 1 and preview is not None:
                # The PNG response is authoritative if the status omits the sequence.
                if type(sequence) is int:
                    highest_reported = max(highest_reported, sequence)
                # Recheck the PNG header if progress advances but status still advertises
                # the previous frame. Never resend that frame as a new sampling step.
                last_sequence = previous[0]
                advertised = sequence if type(sequence) is int else last_sequence
                if type(sequence) is not int or advertised > last_sequence or current >= last_preview_check + 10:
                    last_preview_check = current
                    expected = max(last_sequence, advertised)
                    interrupt()
                    received = self._preview(job_id, expected, current, preview, previous)
                    if received is not None:
                        previous = received
                        published += 1
                    elif advertised == last_sequence and type(sequence) is int:
                        log.info("Tela %s progress=%d%% preview seq=%d 无新预览", job_id, current, advertised)
            # Tela retains only the latest PNG and discards it on completion.
            interval = 0.2 if live else 1.0
            time.sleep(max(0, min(interval, deadline - time.monotonic())))

    def download(self, job_id: str, file: BinaryIO, deadline: float, interrupt: Callable[[], None]) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TelaError("下载视频超时")
        with self.stream("GET", f"/v1/videos/{job_id}/content", timeout=remaining) as response:
            if response.headers.get_content_type() != "video/mp4":
                raise TelaError("下载结果不是 MP4")
            expected = response.length
            if expected is None and not response.chunked:
                raise TelaError("无法确认视频下载是否完整")
            while True:
                interrupt()
                if time.monotonic() >= deadline:
                    raise TelaError("下载视频超时")
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                file.write(chunk)
            if file.tell() == 0 or (expected is not None and file.tell() != expected):
                raise TelaError("视频下载不完整")
