# QUPA

**Query-Conditioned Utility Profiling and Allocation for Efficient Long-Video Understanding**

[Paper (IEEE TCSVT, under review)](#citation) · [GitHub](https://github.com/Horobis/QUPA)

QUPA is a plug-and-play frame-selection front-end for frozen video MLLMs. It first estimates a continuous, query-conditioned utility profile over candidate frames, then converts that profile into a compact visual input via Contrastive Distribution Knapsack (CDK): temporal partitioning, probability-mass-aware frame budgeting, redundancy-aware selection, and importance-aware resolution assignment.

The selector is trained with continuous pseudo-utility targets from a frozen teacher MLLM. The teacher is **not** used at inference. Downstream backbones remain frozen.

This repository releases the selector implementation, a Long-CLIP feature extractor, LMMs-Eval overlays, and evaluation scripts used in the paper. **Training code is not included in this snapshot.**

## News

- **2026-08** Code and pretrained selector weights released for the IEEE TCSVT submission.

## Highlights

- Four complementary scores: semantic relevance (SR), temporal coherence (TC), semantic synergy (SS), and relative importance (RIM), fused into a query-aware utility profile.
- CDK allocates a fixed frame budget across temporal regions instead of independent Top-K ranking.
- Plug-and-play with frozen Qwen2-VL, Qwen3-VL, LLaVA-OneVision, and Video-LLaVA.
- Trained only on LongVideoBench; Video-MME, MLVU, and NExT-QA are zero-shot transfers.

## Results

Accuracy (%) from the paper. `+QUPA` uses the same frame budget as the frozen backbone.

| Method | Frames | LLM | LVB val | Video-MME | NExT-QA | MLVU |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| GPT-4o | 64 | – | 53.3 | 61.9 | – | 64.4 |
| LLaVA-Video | 64 | 7B | 58.9 | 64.4 | – | – |
| Gemini-1.5-Flash | 256 | – | 61.6 | 70.3 | – | – |
| FRAME-VOYAGER | – | 7B | 57.5 | – | 73.9 | 49.8 |
| LLaVA-OneVision | 32 | 7B | 57.2 | 58.2 | 77.4 | 63.4 |
| **+QUPA** | 32 | 7B | **61.0** | **61.9** | **77.8** | **64.0** |
| Video-LLaVA | 8 | 7B | 38.7 | 37.8 | 57.0 | 21.4 |
| **+QUPA** | 8 | 7B | **39.3** | **38.3** | **57.4** | **21.6** |
| Qwen2-VL | 32 | 7B | 52.9 | 51.2 | 78.1 | 58.9 |
| **+QUPA** | 32 | 7B | **59.1** | **57.1** | **78.7** | **61.8** |
| Qwen3-VL | 32 | 8B | 57.5 | 60.1 | 79.3 | 61.0 |
| **+QUPA** | 32 | 8B | **61.6** | **62.5** | **79.7** | **62.4** |

Frame-selection comparison under a fixed 32-frame budget (Qwen3-VL-8B):

| Sampling | Video-MME | LVB val | NExT-QA | Avg. #tokens |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 60.1 | 57.5 | 79.3 | 4158.3 |
| Top-K | 61.2 | 58.4 | 79.1 | 3857.0 |
| AKS | 61.7 | 58.6 | 78.1 | 4425.6 |
| Q-Frame | 58.9 | 59.0 | 75.5 | 1931.8 |
| Bolt | 60.4 | 60.6 | 79.5 | 4324.7 |
| **CDK (ours)** | **62.5** | **61.6** | **79.7** | **2302.8** |

Ablation on LongVideoBench (`K_max = 32`, Qwen2-VL):

| SR | TC | SS | RIM | CDK | Acc. |
| :---: | :---: | :---: | :---: | :---: | ---: |
| ✓ | ✓ | ✓ |  | ✓ | 54.5 |
| ✓ | ✓ |  | ✓ | ✓ | 53.9 |
| ✓ |  | ✓ | ✓ | ✓ | 53.7 |
|  | ✓ | ✓ | ✓ | ✓ | 54.1 |
| ✓ | ✓ | ✓ | ✓ |  | 56.6 |
| ✓ | ✓ | ✓ | ✓ | ✓ | **59.1** |

## Repository layout

```text
QUPA/
├── demo.py                          # run the selector on one LongVideoBench sample
├── model/
│   └── dafs_l.pt                    # released QUPA selector checkpoint
├── model_structure/
│   └── DynamicFrameSelector.py      # utility profiling + CDK
├── model_data/                      # PyTorch dataset wrappers
├── process_data/
│   └── extract_clip_256_feat.py     # Long-CLIP features from uniformly sampled frames
├── lmms-eval/                       # overlays to copy into an LMMs-Eval install
│   ├── models/                      # qwen2_vl_dafs, llava_onevision_dasf, video_llava
│   └── task/                        # LongVideoBench / Video-MME yaml + utils
├── evaluation/                      # accelerate + lmms_eval launch scripts
│   ├── longvideobench/
│   ├── videomme/
│   ├── mlvu/
│   └── nextqa/
└── utils/
```

Some files still use internal aliases `DFS` / `DAFS`. They refer to the same QUPA selector.

## Environment

The paper trains the selector in about 1.5 hours on one NVIDIA A800. Evaluation follows [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval).

```bash
# Python 3.10 recommended
conda create -n qupa python=3.10 -y
conda activate qupa

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate datasets decord pillow tqdm loguru
pip install qwen-vl-utils
pip install git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git
```

Also required:

1. **[Long-CLIP](https://github.com/beichenzhu/Long-CLIP)** — `DynamicFrameSelector` imports `from model import longclip`. Clone it and add that repo root to `PYTHONPATH`, or keep the `sys.path.append(...)` in `model_structure/DynamicFrameSelector.py` and `process_data/extract_clip_256_feat.py` pointed at your Long-CLIP clone.
2. Copy this repository’s `lmms-eval/models/` and `lmms-eval/task/` files **onto** your LMMs-Eval install (same relative paths), or put this repo on `PYTHONPATH` so the overlays are picked up.

This snapshot does **not** ship `qwen3_vl_dafs.py`. Shell scripts that call `--model qwen3_vl_dafs` will fail until that wrapper is added. Qwen2-VL (`qwen2_vl_dafs`), LLaVA-OneVision (`llava_onevision_dasf`), and Video-LLaVA (`video_llava` with `dfs_mode=True`) are present.

## Pretrained weights

| Asset | Role | Where |
| --- | --- | --- |
| `model/dafs_l.pt` | QUPA selector | this repo |
| Long-CLIP-L (`longclip-L.pt`) | frozen visual–text encoder inside the selector | [Long-CLIP release](https://github.com/beichenzhu/Long-CLIP) |
| `Qwen/Qwen2-VL-7B-Instruct` | frozen MLLM | Hugging Face |
| `Qwen/Qwen3-VL-8B-Instruct` | frozen MLLM (paper tables) | Hugging Face |
| LLaVA-OneVision / LLaVA-NeXT-Video-7B-Qwen2 | frozen MLLM | Hugging Face |
| `LanguageBind/Video-LLaVA-7B-hf` | frozen MLLM | Hugging Face |

Edit every hardcoded checkpoint path in Python and in `evaluation/*.sh` before running. Search for `pretrained=` and `clip_model_name`.

## Data preparation

Download the official releases and point local paths at them:

- [LongVideoBench](https://github.com/longvideobench/LongVideoBench)
- [Video-MME](https://github.com/MME-Benchmarks/Video-MME)
- [MLVU](https://github.com/JUNJIE99/MLVU)
- [NExT-QA](https://github.com/doc-doc/NExT-QA)

Update:

- `model_data/module_dfs_dataset.py` — video roots and JSON roots  
- `lmms-eval/task/longvideobench/*.yaml` and `lmms-eval/task/videomme/*.yaml` — `dataset_path`, `cache_dir`, `data_files`  
- `process_data/extract_clip_256_feat.py` — feature output directories  

Optional CLIP features (256 uniformly sampled frames per video):

```bash
python process_data/extract_clip_256_feat.py
```

**How evaluation consumes QUPA frames.** The LMMs-Eval overlays do not call `DynamicFrameSelector` inside `generate_until` by default. Qwen2-VL / LLaVA-OneVision / Video-LLaVA QUPA runs expect each sample’s visual field to be a dict:

```python
{"video": "/path/to/video.mp4", "topk_idx": [ ... frame indices ... ]}
```

Those indices (and optional resolution tags) must be written into the task JSON that `data_files` points to. Produce them with `demo.py` / `DynamicFrameSelector` over your dataset, then launch the `*_dfs.sh` / `*_dafs.sh` scripts.

## Training

**Not released in this repository.** The paper trains only the scoring and fusion modules with AdamW (`lr = 1e-4`, `weight decay = 1e-4`, batch size 1, 100 epochs) on the LongVideoBench selector-training split. The teacher MLLM is used only to write pseudo-utility labels for that split. Hyperparameters of CDK (`τ_c = 0.2`, `α = 1.0`, `β = 0.5`, `K_max = 32`, high/low resolution 151200 / 37800 pixels) are selected on an internal development split and then frozen.

Use the released `model/dafs_l.pt` for evaluation.

## Demo (selector only)

`demo.py` loads Long-CLIP + `DynamicFrameSelector` and runs one LongVideoBench validation example. Set the Long-CLIP checkpoint path and dataset roots first:

```bash
python demo.py
```

## Evaluation

Scripts live under `evaluation/` and call:

```bash
accelerate launch --num_processes N --main_process_port 8000 -m lmms_eval \
  --model <model_name> \
  --model_args pretrained=<BACKBONE>,max_pixels=151200 \
  --task <task_name> \
  --batch_size 1 \
  --log_samples \
  --output_path <OUTPUT_DIR>
```

Replace `pretrained=...` and `--output_path` in every script. `num_processes` is `1` or `8` depending on the file.

| Benchmark | Task name in scripts | QUPA (released wrappers) | Uniform / baseline |
| --- | --- | --- | --- |
| LongVideoBench val | `longvideobench_val_v` | `evaluation/longvideobench/*_dfs.sh` | `*_baseline.sh` |
| Video-MME | `videomme` | `evaluation/videomme/*_dfs.sh` | `*_baseline.sh` |
| MLVU | `mlvu_dev` | `evaluation/mlvu/*_dafs.sh` | `*_baseline.sh` |
| NExT-QA | `nextqa_mc_test` | `evaluation/nextqa/*_dafs.sh` | `*_baseline.sh` |

Released `--model` names that exist in `lmms-eval/models/__init__.py`:

| Wrapper | Typical `--model` | Extra args |
| --- | --- | --- |
| Qwen2-VL + QUPA frames | `qwen2_vl_dafs` | `max_pixels=151200` |
| LLaVA-OneVision + QUPA frames | `llava_onevision_dasf` | `dfs_mode=True` |
| Video-LLaVA + QUPA frames | `video_llava` | `num_frames=8,dfs_mode=True` |
| Uniform Qwen2-VL | `qwen2_vl` | `max_num_frames=32` |

Example after editing paths:

```bash
bash evaluation/longvideobench/qwen2vl_longvideo_dfs.sh
bash evaluation/videomme/qwen2vl_videomme_dfs.sh
bash evaluation/mlvu/qwen2vl_mlvu_dafs.sh
```

Notes:

- Several scripts export `HF_HUB_OFFLINE=1`. Turn that off if the backbone is not already cached.
- `evaluation/longvideobench/qwen3vl/*.sh` and other `qwen3_vl_dafs` launchers are **not runnable** until the Qwen3-VL overlay is added. Paper numbers for Qwen3-VL use the **8B** Instruct checkpoint.
- `evaluation/longvideobench/qwen2vl_longvideo_aks.sh` calls `--model qwen2_vl_dfs`, which is also not registered in this snapshot.
- LLaVA NExT-QA currently has a baseline script only (`llava_onevision_nextqa_baseline.sh`).
- `qwen3vl_longvideo_dfs.sh` contains `--limit 13` (debug). Remove it for a full run.

## Acknowledgements

We thank the authors of [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), [Long-CLIP](https://github.com/beichenzhu/Long-CLIP), Qwen2-VL / Qwen3-VL, LLaVA-OneVision, Video-LLaVA, LongVideoBench, Video-MME, MLVU, and NExT-QA.

## Citation

This work is currently under review at **IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)**.

```bibtex
@article{zhu2026qupa,
  title     = {QUPA: Query-Conditioned Utility Profiling and Allocation for Efficient Long-Video Understanding},
  author    = {Zhu, Yan and Wu, Yue and Chen, Shengbo and Zuo, Fang and Wang, Shuhui},
  journal   = {IEEE Transactions on Circuits and Systems for Video Technology},
  year      = {2026},
  note      = {Under review}
}
```
