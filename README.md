# SPAN

Official PyTorch implementation of the AAAI-27 paper **SPAN: Salient Point-Guided Supervision for Zero-Shot Video Moment Retrieval**.

## Installation

```bash
conda create -n span python=3.10
conda activate span
pip install -r requirements.txt
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng
```

## Data Preparation

Download the extracted features (I3D for Charades-STA and C3D for ActivityNet Captions) following [CPL](https://github.com/minghangz/cpl#data-preparation), and organize them as follows:

```text
data/charades/i3d_features.hdf5
data/activitynet/sub_activitynet_v1-3.c3d.hdf5
```

## Training and Evaluation

```bash
# Train the model
python train.py --config-path config/charades_sta.json --tag span
python train.py --config-path config/activitynet.json --tag span

# Evaluate a checkpoint
python train.py --config-path config/charades_sta.json --eval --resume checkpoints/charades/span/model-best.pt
```

## Pseudo-Label Generation (Optional)

### Environment and Dependencies

```bash
conda create -n span-gen python=3.11
conda activate span-gen

pip install torch torchvision transformers qwen-vl-utils accelerate flash-attn dashscope "moviepy<2"
```

### Pretrained Models

Download the models from Hugging Face ([Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), and [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B)):

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir weights/Qwen3-VL-8B-Instruct
hf download Qwen/Qwen3-8B --local-dir weights/Qwen3-8B
hf download Qwen/Qwen3-Embedding-8B --local-dir weights/Qwen3-Embedding-8B
```

### Training Videos

Taking Charades-STA as an example, download the [Charades videos](https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip) and filter the training split videos using the [official Charades-STA annotations](https://github.com/jiyanggao/TALL#charades-sta-anno-download) (e.g., into `/path/to/train/videos`).

### Generation Pipeline

Caption generation calls `Qwen3.5-plus` via the DashScope API. Export your API key and run the four-stage pipeline sequentially:

```bash
export DASHSCOPE_API_KEY="your_api_key"

python data_video_generator/extract_keyframes.py --video_dir /path/to/train/videos --model-path weights/Qwen3-VL-8B-Instruct
python data_video_generator/generate_captions.py --video_dir /path/to/train/videos
python data_video_generator/normalize_captions.py --model-path weights/Qwen3-8B
python data_video_generator/consolidate_points.py --model-path weights/Qwen3-Embedding-8B
```

To train with the generated pseudo-labels, set `dataset.train_data` in the configuration file (e.g., `config/charades_sta.json`) to `data_video_generator/generated/pseudo_train.json`.

## Acknowledgments

We thank the authors of [CPL](https://github.com/minghangz/cpl) for their open-source codebase, on which our localizer is built.
