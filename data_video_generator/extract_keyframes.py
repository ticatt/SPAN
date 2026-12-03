"""Score Charades-STA clips and save the segments selected by peak detection."""

import argparse
import os
from typing import List

import numpy as np
import torch
from moviepy.editor import VideoFileClip
from PIL import Image
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def load_model(model_dir: str):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False)
    return model, processor


def get_qwen_match_score(
    frame_image_list: list, model, processor, video_fps: float,
    total_pixels=20480 * 32 * 32, min_pixels=64 * 32 * 32, max_frames=2048,
) -> float:
    question = (
        f"Analyze this video segment. Determine if there is a significant "
        "dynamic action or event occurring in the segment, as opposed to a static scene or camera movement. "
        "Answer Yes only if a distinct action is visible. Answer No if it is a background or static scene. "
        "Please answer with only 'Yes' or 'No'."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "video": frame_image_list,
                    "total_pixels": total_pixels,
                    "min_pixels": min_pixels,
                    "max_frames": max_frames,
                    'sample_fps': video_fps,
                },
                {"type": "text", "text": question},
            ]
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        [messages], return_video_kwargs=True, image_patch_size=16, return_video_metadata=True,
    )
    if video_inputs is not None:
        video_inputs, video_metadatas = zip(*video_inputs)
        video_inputs, video_metadatas = list(video_inputs), list(video_metadatas)
    else:
        video_metadatas = None
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, video_metadata=video_metadatas, **video_kwargs, do_resize=False, return_tensors="pt")
    inputs = inputs.to('cuda')

    yes_token_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_token_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]

    with torch.no_grad():
        outputs = model(**inputs)
        last_token_logits = outputs.logits[0, -1, :]
        yes_score = last_token_logits[yes_token_id]
        no_score = last_token_logits[no_token_id]
        probs = torch.softmax(torch.stack([yes_score, no_score]), dim=0)
    return probs[0].item()


def determine_sampling_interval(duration: float) -> float:
    """Return an interval based on video length."""
    if duration <= 60:
        return 1.0
    if duration <= 120:
        return 2.0
    if duration <= 180:
        return 3.0
    return 5.0


def sample_video_segments(video_path: str, log: str, sample_fps: float = 5.0, segment_length: float = 2.0):
    segments = []
    try:
        clip = VideoFileClip(video_path)
    except Exception as e:
        msg = f"Failed to load video: {video_path}\nError: {e}\n"
        print(msg)
        log.write(msg)
        return [], None, 0.0

    duration = clip.duration
    if duration <= 0:
        msg = f"[WARN] video duration <= 0: {video_path}\n"
        print(msg)
        log.write(msg)
        clip.close()
        return [], None, duration
    step = determine_sampling_interval(duration)
    start = 0.0
    while start < duration:
        end = min(start + segment_length, duration)
        mid = (start+end) / 2
        sample_num = int((end - start) * sample_fps)
        frame_times = np.linspace(start, end, sample_num)

        frames = []
        for t in frame_times:
            try:
                frame_np = clip.get_frame(float(t))
                frames.append(Image.fromarray(frame_np))
            except Exception:
                continue

        if frames:
            segments.append((mid, frames))

        start += step

    return segments, clip, duration


def analyze_video(
    video_dir: str,
    save_dir: str,
    log_path: str,
    model_dir: str,
    edge_keep_threshold: float = 0.5,
    min_relative_height: float = 0.15,
):
    print(f"Loading model from {model_dir} ...")
    model, processor = load_model(model_dir)

    with open(log_path, 'a') as f:
        files = sorted(os.listdir(video_dir))
        for fname in tqdm(files, desc="Processing videos"):
            if not fname.endswith(".mp4"):
                continue
            vid = os.path.splitext(fname)[0]
            video_path = os.path.join(video_dir, vid + '.mp4')
            output_path = os.path.join(save_dir, vid)

            if os.path.exists(output_path):
                tqdm.write(f"Skip {vid}, already processed.")
                continue

            segment_length = 2.0
            sample_fps = 5.0
            segments, clip, duration = sample_video_segments(video_path, f, sample_fps=sample_fps, segment_length=segment_length)
            if clip is None:
                continue
            times = []
            keyframe_scores = []
            for center_time, frames in tqdm(segments):
                try:
                    score_action = get_qwen_match_score(frames, model, processor, sample_fps)
                except Exception as e:
                    msg = f"Model scoring failed for segment at {center_time:.2f} in {vid}: {e}\n"
                    print(msg)
                    f.write(msg)
                    continue

                times.append(center_time)
                keyframe_scores.append(score_action)
            min_peak_distance = max(0.5, segment_length)
            peak_indices = find_keyframe_peaks(
                times,
                keyframe_scores,
                edge_keep_threshold,
                min_relative_height,
                min_peak_distance,
            )
            peak_times = [times[i] for i in peak_indices]
            print("Selected peak frames (seconds):", ", ".join(f"{t:.1f}" for t in peak_times) or "None")

            # Save a clip centered on each selected peak.
            keyframe_idx = [t / duration for t in peak_times]
            os.makedirs(output_path, exist_ok=True)
            for i, rel in enumerate(keyframe_idx):
                timestamp = float(rel) * duration
                seg_start = max(0.0, timestamp - segment_length / 2.0)
                seg_end = min(duration, seg_start + segment_length)
                if seg_end - seg_start < segment_length and seg_end == duration:
                    seg_start = max(0.0, seg_end - segment_length)
                seg_fname = os.path.join(output_path, f"segment_{i:03d}_{rel:.6f}.mp4")
                try:
                    sub = clip.subclip(seg_start, seg_end)
                    sub.write_videofile(
                        seg_fname,
                        codec="libx264",
                        fps=sample_fps,
                        audio=False,
                        verbose=False,
                        logger=None,
                    )
                    print(f"Saved video segment {seg_fname} (start={seg_start:.2f} end={seg_end:.2f})")
                except Exception as e:
                    msg = f"Failed to save segment for {vid} at {seg_start:.2f}-{seg_end:.2f}: {e}\n"
                    print(msg)
                    f.write(msg)
            clip.close()


def find_keyframe_peaks(
    times: List[float],
    scores: List[float],
    edge_keep_threshold: float = 0.5,
    min_relative_height: float = 0.15,
    min_peak_distance: float = 2.0,
) -> List[int]:
    """Return indices of key peaks using relative height and distance suppression."""

    n = len(scores)
    if n == 0:
        return []

    candidates: List[int] = []
    if scores[0] >= edge_keep_threshold:
        candidates.append(0)

    for i in range(1, n - 1):
        left = scores[i - 1]
        mid = scores[i]
        right = scores[i + 1]
        if mid >= left and mid >= right:
            if mid > left or mid > right:
                candidates.append(i)
            elif not candidates or candidates[-1] != i - 1:
                candidates.append(i)

    if scores[-1] >= edge_keep_threshold:
        if candidates and candidates[-1] == n - 2 and scores[-2] == scores[-1]:
            candidates[-1] = n - 1
        elif not candidates or candidates[-1] != n - 1:
            candidates.append(n - 1)

    if not candidates:
        return []

    scores_arr = np.asarray(scores, dtype=float)
    median = float(np.median(scores_arr))
    perc90 = float(np.percentile(scores_arr, 90))
    ratio = max(min_relative_height, 0.0)
    if np.isclose(perc90, median):
        adaptive_thresh = max(edge_keep_threshold, perc90 * ratio)
    else:
        adaptive_thresh = max(edge_keep_threshold, median + (perc90 - median) * ratio)

    filtered = []
    for idx in candidates:
        if scores[idx] >= adaptive_thresh or (
            (idx == 0 or idx == n - 1) and scores[idx] >= edge_keep_threshold
        ):
            filtered.append(idx)

    if not filtered and scores[0] >= edge_keep_threshold:
        filtered.append(0)
    if not filtered and scores[-1] >= edge_keep_threshold:
        filtered.append(n - 1)

    if not filtered:
        return []

    if min_peak_distance <= 0 or len(filtered) == 1:
        return sorted(dict.fromkeys(filtered))

    sorted_candidates = sorted(filtered, key=lambda idx: scores[idx], reverse=True)
    kept: List[int] = []
    for idx in sorted_candidates:
        if all(abs(times[idx] - times[j]) >= min_peak_distance for j in kept):
            kept.append(idx)

    return sorted(kept)


def parse_args():
    parser = argparse.ArgumentParser(description="Extract salient video segments")
    parser.add_argument(
        "--video_dir",
        required=True,
        help="Directory of training MP4 files")
    parser.add_argument(
        "--save_dir",
        default="cache_data/charades_segments",
        help="Directory for selected video clips")
    parser.add_argument(
        "--model-path",
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Local model directory or Hugging Face model ID",
    )
    parser.add_argument(
        "--log-path",
        default="keyframe_extraction.log",
        help="Path to save the log file",
    )
    parser.add_argument(
        "--edge-keep-threshold",
        type=float,
        default=0.5,
        help="Minimum score for keeping first/last frames as peaks",
    )
    parser.add_argument(
        "--min-relative-height",
        type=float,
        default=0.15,
        help="Blend ratio between median and 90th percentile to keep a candidate",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    analyze_video(
        video_dir=args.video_dir,
        save_dir=args.save_dir,
        model_dir=args.model_path,
        log_path=args.log_path,
        edge_keep_threshold=args.edge_keep_threshold,
        min_relative_height=args.min_relative_height,
    )


if __name__ == "__main__":
    main()
