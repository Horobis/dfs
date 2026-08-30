export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DECORD_EOF_RETRY_MAX=40960
export VIDEO_READER_BACKEND=torchvision
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

accelerate launch --num_processes 1 --main_process_port 8000 -m lmms_eval \
    --model qwen3_vl \
    --force_simple \
    --model_args pretrained=/mnt/data_A/zhuyan/HugModel/Qwen/Qwen3-VL-4B-Instruct,max_pixels=151200,min_pixels=143360,max_num_frames=32 \
    --task longvideobench_val_v \
    --batch_size 1 \
    --limit 13 \
    --log_samples \
    --log_samples_suffix qwen2_vl_7b_longvideobench_val_v \
    --output_path /mnt/data_A/zhuyan/PythonProject/DFS_255/result/longvideobench/