"""Phase 4 tests: bounded-memory MiniMaxH3VideoVAE streaming parity, peak bounds, and memory guards."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules.motion_context.joint_decode import (
    encode_decoded_group_to_mp4,
    iter_decode_audio_halo,
)
from modules.motion_context.planner import h3_audio_sample_range
from modules.motion_context.streaming_vae import (
    detect_video_vae_streaming_mode,
    iter_decode_video_streaming,
)


class _FaithfulMiniMaxH3TemporalVAE:
    """Faithful copy of ComfyUI's MiniMaxH3VideoVAE temporal decode algorithm for parity testing."""

    noncausal = False
    clip_length = 17
    vae_ratio_t = 4
    token_drop = 3
    tokens_chunk_size = 5
    token_overlap = 2
    frame_pre_padding = 3
    frame_overlap = 5
    still_frame = None

    def __init__(self, spatial_scale: int = 2) -> None:
        torch.manual_seed(7)
        self.spatial_scale = spatial_scale
        self.latents_mean = torch.linspace(-0.2, 0.2, 24)
        self.latents_std = torch.linspace(0.8, 1.2, 24)
        self.proj = torch.randn((3, 24)) * 0.1
        self.decode_calls: list[int] = []

    def _decode_temporal_chunks(self, z_len: int) -> tuple[int, int]:
        pseudo_total_tokens = z_len + self.token_drop
        pad_tokens = (-pseudo_total_tokens) % self.tokens_chunk_size
        pseudo_total_tokens += pad_tokens
        num_chunks = pseudo_total_tokens // self.tokens_chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += self.tokens_chunk_size
            num_chunks += 1
        return pad_tokens, num_chunks

    def decode_output_shape(self, z_shape: tuple[int, ...]) -> tuple[int, int, int, int, int]:
        b, _, z_len, h, w = z_shape
        if z_len == 1:
            out_t = 1
        else:
            out_t = max(1, (z_len - 2) // 5 * 17 + 5)
        return (b, 3, out_t, h * self.spatial_scale, w * self.spatial_scale)

    def _adaptive_decode(self, clip_z: torch.Tensor, frame_slice: slice | None = None) -> torch.Tensor:
        self.decode_calls.append(int(clip_z.shape[2]))
        b, c, t_lat, h, w = clip_z.shape
        # Produce [b, 3, t_lat * vae_ratio_t, h*scale, w*scale] in [-1, 1]
        # Include cross-token temporal mixing so any token slicing mistake causes visible divergence.
        mixed = clip_z.clone()
        if t_lat > 1:
            mixed[:, :, 1:] = 0.75 * mixed[:, :, 1:] + 0.25 * clip_z[:, :, :-1]
        rgb = torch.einsum("oc,bcthw->bothw", self.proj, mixed)
        rgb = torch.tanh(rgb)
        # Expand temporal by vae_ratio_t with deterministic per-subframe ramps
        sub = torch.linspace(-0.08, 0.08, self.vae_ratio_t).view(1, 1, 1, self.vae_ratio_t, 1, 1)
        out = (rgb.unsqueeze(3) + sub).reshape(b, 3, t_lat * self.vae_ratio_t, h, w)
        out = out.repeat_interleave(self.spatial_scale, dim=3).repeat_interleave(self.spatial_scale, dim=4)
        if frame_slice is not None:
            out = out[:, :, frame_slice, :, :]
        return out

    def blend(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int = -3) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        if blend_extent <= 0:
            return b
        out = b.clone()
        weights = torch.linspace(0.0, 1.0, blend_extent, dtype=b.dtype, device=b.device)
        view_shape = [1] * b.ndim
        view_shape[dim] = blend_extent
        w = weights.view(*view_shape)
        out[:, :, :blend_extent] = a[:, :, -blend_extent:] * (1.0 - w) + b[:, :, :blend_extent] * w
        return out

    def _finalize_pixels(self, part: torch.Tensor) -> torch.Tensor:
        return ((part + 1.0) * 0.5).clamp(0.0, 1.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Exact reference decode matching comfy/ldm/minimax/vae.py:902-1013."""
        latents_mean = self.latents_mean.view(1, -1, 1, 1, 1).to(z)
        latents_std = self.latents_std.view(1, -1, 1, 1, 1).to(z)
        z = z * latents_std + latents_mean
        if z.shape[2] == 1:
            first = slice(self.frame_pre_padding, self.frame_pre_padding + 1)
            return self._finalize_pixels(
                self._adaptive_decode(z.repeat(1, 1, self.tokens_chunk_size, 1, 1), first)
            )
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        output_buffer = torch.empty(self.decode_output_shape(z.shape), dtype=torch.float32)
        pad_tokens, num_chunks = self._decode_temporal_chunks(z.shape[2])
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
        dec_overlap = None
        write_pos = 0

        def write_part(part: torch.Tensor) -> None:
            nonlocal write_pos
            part_frames = part.shape[2]
            if part_frames <= 0:
                return
            part = self._finalize_pixels(part)
            copy_frames = min(part_frames, max(0, output_buffer.shape[2] - write_pos))
            if copy_frames > 0:
                output_buffer[:, :, write_pos : write_pos + copy_frames].copy_(part[:, :, :copy_frames])
                write_pos += copy_frames

        for i in range(num_chunks):
            t_start = i * self.tokens_chunk_size
            t_end = t_start + self.tokens_chunk_size + self.token_overlap
            clip_dec = self._adaptive_decode(z[:, :, t_start:t_end])
            for j in range(split_count):
                f_start = j * chunk_dec
                f_end = min(f_start + chunk_dec, clip_dec.shape[2])
                chunk = clip_dec[:, :, f_start:f_end][:, :, self.frame_pre_padding :]
                if j == 0:
                    if dec_overlap is not None:
                        chunk = self.blend(dec_overlap, chunk, self.frame_overlap, dim=-3)
                        dec_overlap = None
                    write_part(chunk)
                else:
                    dec_overlap = chunk.contiguous()
            if i == num_chunks - 1 and dec_overlap is not None:
                write_part(dec_overlap)
                dec_overlap = None
        return output_buffer


class _VAEWrapper:
    def __init__(self, first_stage: object) -> None:
        self.first_stage_model = first_stage
        self.device = torch.device("cpu")
        self.vae_dtype = torch.float32
        self.process_output = lambda img: img


@pytest.mark.parametrize(
    ("z_len", "crop_start", "crop_end"),
    [
        (1, 0, 1),
        (2, 0, 5),
        (7, 0, 22),
        (12, 5, 34),
        (37, 0, 124),
        (47, 22, 146),
        (77, 0, 248),
    ],
)
def test_mem01_temporal_streaming_matches_reference_decode_bit_exact(z_len, crop_start, crop_end):
    first_stage = _FaithfulMiniMaxH3TemporalVAE(spatial_scale=2)
    vae = _VAEWrapper(first_stage)
    assert detect_video_vae_streaming_mode(vae) == "minimax_h3_temporal"

    torch.manual_seed(100 + z_len)
    z = torch.randn((1, 24, z_len, 4, 4), dtype=torch.float32)

    ref_float = first_stage.decode(z)
    ref_uint8 = (
        ref_float[0, :, crop_start:crop_end]
        .permute(1, 2, 3, 0)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .contiguous()
    )

    first_stage.decode_calls.clear()
    streamed_chunks = list(
        iter_decode_video_streaming(vae, z, crop_start_frame=crop_start, crop_end_frame=crop_end)
    )
    assert streamed_chunks
    # Every yielded chunk is strictly bounded to <= 17 frames (O(1) peak memory!)
    assert all(chunk.dtype == torch.uint8 and chunk.shape[0] <= 17 for chunk in streamed_chunks)
    # Every _adaptive_decode call received at most 7 latent tokens!
    assert all(tokens <= 7 for tokens in first_stage.decode_calls)

    streamed = torch.cat(streamed_chunks, dim=0)
    assert streamed.shape == ref_uint8.shape
    assert torch.equal(streamed, ref_uint8)


def test_mem01_temporal_streaming_early_terminates_after_crop_end():
    first_stage = _FaithfulMiniMaxH3TemporalVAE(spatial_scale=2)
    vae = _VAEWrapper(first_stage)
    # 77 tokens = 260 frames (16 chunks), but we only request frames [0, 34) -> should stop early!
    z = torch.randn((1, 24, 77, 4, 4), dtype=torch.float32)
    chunks = list(iter_decode_video_streaming(vae, z, crop_start_frame=0, crop_end_frame=34))
    assert sum(c.shape[0] for c in chunks) == 34
    # Full 77-token decode needs 15 chunks; stopping at frame 34 needs only 2 chunks!
    assert len(first_stage.decode_calls) == 2


def test_mem02_noncausal_streaming_matches_reference_decode_bit_exact():
    class _FaithfulNoncausalDecoder:
        block = 5

        def iter_decode(self, projected: torch.Tensor):
            # Yield 17-frame blocks for each 5-token chunk (matching Sol-H3-VAE)
            b, _, t_lat, h, w = projected.shape
            frame_cursor = 0
            for idx in range(0, t_lat, self.block):
                chunk = projected[:, :, idx : idx + self.block]
                t_frames = 4 * chunk.shape[2] - 3
                part = torch.tanh(chunk[:, :3, :1]).expand(b, 3, t_frames, h, w).clone()
                part = part + torch.linspace(0.0, 0.1, t_frames).view(1, 1, t_frames, 1, 1)
                yield frame_cursor, part
                frame_cursor += t_frames

    class _FaithfulNoncausalVAE:
        noncausal = True

        def __init__(self) -> None:
            self.latents_mean = torch.zeros(24)
            self.latents_std = torch.ones(24)
            self.decoder = _FaithfulNoncausalDecoder()

        def post_quant_conv(self, z: torch.Tensor) -> torch.Tensor:
            return z * 0.5

        def decode_output_shape(self, z_shape: tuple[int, ...]) -> tuple[int, int, int, int, int]:
            b, _, t_lat, h, w = z_shape
            out_t = 1 if t_lat == 1 else (4 * t_lat - 3 * -(-t_lat // 5))
            return (b, 3, out_t, h, w)

        def _finalize_pixels(self, part: torch.Tensor) -> torch.Tensor:
            return ((part + 1.0) * 0.5).clamp(0.0, 1.0)

        def decode_noncausal(self, z: torch.Tensor) -> torch.Tensor:
            buf = torch.empty(self.decode_output_shape(z.shape), dtype=torch.float32)
            still = z.shape[2] == 1
            if still:
                z = z.repeat(1, 1, self.decoder.block, 1, 1)
            for f0, part in self.decoder.iter_decode(self.post_quant_conv(z)):
                if still:
                    buf.copy_(self._finalize_pixels(part[:, :, :1]))
                    break
                buf[:, :, f0 : f0 + part.shape[2]].copy_(self._finalize_pixels(part))
            return buf

    first_stage = _FaithfulNoncausalVAE()
    vae = _VAEWrapper(first_stage)
    assert detect_video_vae_streaming_mode(vae) == "minimax_h3_noncausal"

    for z_len, c_start, c_end in ((1, 0, 1), (12, 5, 34)):
        z = torch.randn((1, 24, z_len, 4, 4), dtype=torch.float32)
        ref = first_stage.decode_noncausal(z)[0, :, c_start:c_end].permute(1, 2, 3, 0)
        ref_u8 = ref.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).contiguous()
        streamed = torch.cat(
            list(iter_decode_video_streaming(vae, z, crop_start_frame=c_start, crop_end_frame=c_end)),
            dim=0,
        )
        assert torch.equal(streamed, ref_u8)


def test_mem03_generic_vae_enforces_memory_budget_guard():
    called = False

    class _GenericOpaqueVAE:
        def decode(self, z: torch.Tensor) -> torch.Tensor:
            nonlocal called
            called = True
            t_px = max(1, (z.shape[2] - 2) // 5 * 17 + 5)
            return torch.full((1, t_px, z.shape[3] * 16, z.shape[4] * 16, 3), 0.5)

    vae = _GenericOpaqueVAE()
    assert detect_video_vae_streaming_mode(vae) == "generic_vae_decode"

    # 77 tokens (260 frames) at 1080p latent (68x120 => 1088x1920) needs ~6.5 GiB float32 -> blocked BEFORE decode!
    huge_z = torch.zeros((1, 24, 77, 68, 120), dtype=torch.float32)
    with pytest.raises(MemoryError, match="不支持原生流式解码"):
        list(iter_decode_video_streaming(vae, huge_z, max_generic_buffer_bytes=512 * 1024 * 1024))
    assert called is False

    # Small latent within budget succeeds and yields bounded chunks!
    small_z = torch.zeros((1, 24, 12, 2, 2), dtype=torch.float32)
    chunks = list(iter_decode_video_streaming(vae, small_z, crop_start_frame=0, crop_end_frame=39))
    assert called is True
    assert all(c.shape[0] <= 17 for c in chunks)
    assert sum(c.shape[0] for c in chunks) == 39


def test_mem04_end_to_end_streaming_video_and_halo_audio_to_real_ffmpeg(tmp_path):
    from utils.video import ffprobe_info, get_ffmpeg_path

    if get_ffmpeg_path("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    first_stage = _FaithfulMiniMaxH3TemporalVAE(spatial_scale=8)  # 4x4 latent -> 32x32 RGB
    vae = _VAEWrapper(first_stage)

    class _StubBigVGAN:
        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return torch.zeros((1, 2, z.shape[-1] * 800), dtype=torch.float32)

    # 77 video tokens (260 frames) cropped to 248 frames + 434 audio ticks (10.85s) cropped to 248f @ 24fps
    video_z = torch.randn((1, 24, 77, 4, 4), dtype=torch.float32)
    audio_z = torch.randn((1, 32, 2, 434), dtype=torch.float32)
    a_start, a_end = h3_audio_sample_range(0, 248, fps_num=24, fps_den=1, sample_rate=32000)

    dest = tmp_path / "streamed_248f.mp4"
    out = encode_decoded_group_to_mp4(
        iter_decode_video_streaming(vae, video_z, crop_start_frame=0, crop_end_frame=248),
        destination=dest,
        fps=24.0,
        expected_frames=248,
        audio_chunks=iter_decode_audio_halo(_StubBigVGAN(), audio_z, core_ticks=128, halo_ticks=16),
        audio_crop_start_sample=a_start,
        audio_crop_end_sample=a_end,
        sample_rate=32000,
    )
    assert out.is_file()
    info = ffprobe_info(str(out))
    assert info["has_video"] is True
    assert info["has_audio"] is True
    assert info["frame_count"] == 248
    assert info["width"] == 32
    assert info["height"] == 32
