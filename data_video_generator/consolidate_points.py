import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
from typing import List

import numpy as np
import torch
from tqdm import tqdm

from caption_embed import Qwen3Embedding


def compute_similarities(emb: Qwen3Embedding, lines: List[str], dim: int = -1):
    """Return the pairwise cosine similarities between caption embeddings."""
    if not lines:
        return np.zeros((0, 0), dtype=float)
    with torch.no_grad():
        vectors = emb.encode(lines, dim=dim)
    vectors = vectors.cpu()
    # The dot product gives cosine similarity because the embeddings have unit norm.
    sims = (vectors @ vectors.t()).numpy()
    return sims


def load_json(filename):
    with open(filename, encoding='utf8') as fr:
        return json.load(fr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", default="data_video_generator/generated/normalized_captions.json", help="Path to normalized captions")
    parser.add_argument("--model-path", default="Qwen/Qwen3-Embedding-8B", help="Local model directory or Hugging Face model ID")
    parser.add_argument("--dim", type=int, default=-1, help="Optional output dimension (prefix) from embedding; -1 to use full")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA even if available")
    parser.add_argument("--adj-threshold", type=float, default=0.8,
                        help="Threshold for adjacent-caption similarity; consecutive captions with sim(i,i+1)>thr will be grouped")
    args = parser.parse_args()

    data = load_json(args.data_file)
    if not data:
        print(f"No data found in {args.data_file}")
        return

    new_data = []
    use_cuda = (not args.no_cuda) and torch.cuda.is_available()
    print(f"Instantiating embedding model {args.model_path} (use_cuda={use_cuda})...")
    emb = Qwen3Embedding(args.model_path, use_cuda=use_cuda)

    grouped = {}
    for item in data:
        if not isinstance(item, (list, tuple)) or len(item) < 6:
            continue
        vid = item[0]
        caption = item[5]
        point_time = item[4]
        grouped.setdefault(vid, []).append((point_time, caption, item))

    for vid in tqdm(sorted(grouped)):
        entries = grouped[vid]
        entries.sort(key=lambda x: x[0])
        captions = [e[1] for e in entries]
        print(f"Encoding {len(captions)} captions for video {vid}...")
        sims = compute_similarities(emb, captions, dim=args.dim)
        groups = []
        thr = float(args.adj_threshold)
        n = sims.shape[0]
        if n > 1:
            adj = [sims[i, i+1] > thr for i in range(n-1)]
            i = 0
            while i < len(adj):
                if not adj[i]:
                    i += 1
                    continue
                start = i
                j = i
                while j+1 < len(adj) and adj[j+1]:
                    j += 1
                end = j+1  # Inclusive index of the last caption in the group.
                groups.append((start, end))
                i = j+1
        for s_idx, e_idx in groups:
            adjust_time = (float(entries[s_idx][0]) + float(entries[e_idx][0])) / 2
            adjust_data = entries[s_idx][2].copy()
            adjust_data[4] = adjust_time  # Field 4 stores the point timestamp.
            new_data.append(adjust_data)

        n_entries = len(entries)
        in_group = [False] * n_entries
        for s_idx, e_idx in groups:
            for i in range(s_idx, e_idx + 1):
                in_group[i] = True
        for idx, flag in enumerate(in_group):
            if not flag:
                new_data.append(entries[idx][2])
    save_path = "data_video_generator/generated/pseudo_train.json"
    print(f"len(data): {len(data)}, len(new_data): {len(new_data)}")
    with open(save_path, "w", encoding="utf-8") as fw:
        json.dump(new_data, fw, ensure_ascii=False, indent=2)
        print(f"Saved result to {save_path}")


if __name__ == '__main__':
    main()
