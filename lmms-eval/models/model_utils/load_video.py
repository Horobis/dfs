import os
import av
import numpy as np
from av.codec.context import CodecContext
from decord import VideoReader, cpu


def load_video_decord(video_path, max_frames_num):
    if type(video_path) == str:
        vr = VideoReader(video_path, ctx=cpu(0))
    else:
        vr = VideoReader(video_path[0], ctx=cpu(0))
    total_frame_num = len(vr)
    uniform_sampled_frames = np.linspace(0, total_frame_num - 1, max_frames_num, dtype=int)
    frame_idx = uniform_sampled_frames.tolist()
    spare_frames = vr.get_batch(frame_idx).asnumpy()
    return spare_frames  # (frames, height, width, channels)


# This one is faster
def record_video_length_stream(container, indices):
    frames = []
    if len(indices) == 0:
        return frames

    indices = np.array(indices, dtype=int)
    index_set = set(indices.tolist())
    start_index = int(indices[0])
    end_index = int(indices[-1])

    for i, frame in enumerate(container.decode(video=0)):
        if i > end_index:
            break
        if i >= start_index and i in index_set:
            frames.append(frame)
    return frames


# This one works for all types of video
def record_video_length_packet(container):
    frames = []
    for packet in container.demux(video=0):
        for frame in packet.decode():
            frames.append(frame)
    return frames


def _build_indices(total_frames, num_frm, frame_indices=None):
    if total_frames <= 0:
        return np.array([], dtype=int)

    if frame_indices is not None:
        idx = np.array(frame_indices, dtype=int)
        idx = idx[(idx >= 0) & (idx < total_frames)]
        if len(idx) > 0:
            return idx

    sampled_frm = min(total_frames, num_frm)
    return np.linspace(0, total_frames - 1, sampled_frm, dtype=int)


def read_video_pyav(video_path, num_frm=8, frame_indices=None):
    video_path = str(video_path)

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if os.path.getsize(video_path) == 0:
        raise RuntimeError(f"Video file is empty: {video_path}")

    is_webm_or_mkv = video_path.lower().endswith((".webm", ".mkv"))
    frames = []

    # 1) mp4 等优先尝试 stream 方式（快）
    if not is_webm_or_mkv:
        try:
            with av.open(video_path) as container:
                total_frames = container.streams.video[0].frames
                total_frames = int(total_frames) if total_frames is not None else 0

                # 注意：很多视频 total_frames 可能是 0，不可直接信任
                if total_frames > 0:
                    indices = _build_indices(total_frames, num_frm, frame_indices)
                    frames = record_video_length_stream(container, indices)
        except Exception:
            # 失败后走 packet 兜底
            frames = []

    # 2) stream 失败或 webm/mkv，走 packet 全解码（稳）
    if len(frames) == 0:
        with av.open(video_path) as container:
            all_frames = record_video_length_packet(container)

        total_frames = len(all_frames)
        indices = _build_indices(total_frames, num_frm, frame_indices)

        if len(indices) > 0:
            frames = [all_frames[i] for i in indices]
        else:
            frames = []

    if len(frames) == 0:
        raise RuntimeError(f"No frames decoded/sampled from video: {video_path}")
    # print("frame len:",len( frames))
    arr = [x.to_ndarray(format="rgb24") for x in frames]
    return np.stack(arr, axis=0)