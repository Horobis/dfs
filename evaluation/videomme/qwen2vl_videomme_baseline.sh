export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VIDEO_READER_BACKEND=torchvision
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

accelerate launch --num_processes 8 --main_process_port 8000 -m lmms_eval \
  --model qwen2_vl \
  --model_args pretrained="/mnt/data_A/zhuyan/HugModel/Qwen/Qwen2-VL-7B-Instruct",max_pixels=151200 \
  --tasks videomme \
  --batch_size 1 \
  --limit 10 \
  --log_samples \
  --log_samples_suffix qwen2_vl_7b_vieomme \
  --output_path /mnt/data_A/zhuyan/PythonProject/DFS_255/result/videomme/