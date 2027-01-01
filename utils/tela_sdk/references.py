"""Typed Tela references for a segment or a sequence of context windows."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass


@dataclass(frozen=True, repr=False)
class References:
    images: tuple[bytes, ...] = ()
    videos: tuple[bytes, ...] = ()
    audios: tuple[bytes, ...] = ()
    size: str = "match"


def reference_fields(groups: tuple[References, ...], *, allow_empty: bool = False) -> dict[str, list[dict[str, str]]]:
    if not groups:
        raise ValueError("Tela 需要参考素材。")
    first = groups[0]
    for group in groups:
        if not allow_empty and not (group.images or group.videos or group.audios):
            raise ValueError("Tela 参考模式需要至少一张图片、一段视频或音频。")
        if group.size not in ("match", "max"):
            raise ValueError("Tela 参考图尺寸仅支持 match 或 max。")
        if group.audios != first.audios:
            raise ValueError("Tela 独立音频无法按窗口分配，同一窗口组请共用相同的音频参考。")

    fields = {}
    for key, mime, attr in (
        ("refs", "image/png", "images"),
        ("videos", "video/mp4", "videos"),
        ("audios", "audio/wav", "audios"),
    ):
        # Keep each window's original order, including repeated references. Only
        # collapse a whole identical sequence so local numbering stays stable.
        shared = all(
            getattr(g, attr) == getattr(first, attr) and (attr != "images" or g.size == first.size)
            for g in groups
        )
        active = groups[:1] if shared else groups
        if key in ("videos", "audios") and sum(len(getattr(group, attr)) for group in active) > 16:
            raise ValueError(f"Tela 每次最多支持 16 个 {attr} 参考素材。")
        entries = []
        for index, group in enumerate(active):
            for data in getattr(group, attr):
                if not data:
                    raise ValueError(f"Tela {attr} 参考素材为空。")
                entry = {"data": f"data:{mime};base64," + b64encode(data).decode("ascii")}
                if attr == "images":
                    entry["size"] = group.size
                if not shared:
                    entry["window"] = str(index)
                entries.append(entry)
        if entries:
            fields[key] = entries
    return fields
