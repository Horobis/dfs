export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DECORD_EOF_RETRY_MAX=40960

accelerate launch --num_processes 8 --main_process_port 8000 -m lmms_eval \
    --model qwen3_vl_dafs \
    --model_args pretrained=/mnt/data_A/zhuyan/HugModel/Qwen/Qwen3-VL-4B-Instruct,max_pixels=151200,min_pixels=143360,max_pixels=151200 \
    --tasks longvideobench_val_v \
    --batch_size 1 \
    --limit 13 \
    --log_samples \
    --log_samples_suffix qwen3_vl_dfs_4b_longvideobench_val_v \
    --output_path /mnt/data_A/zhuyan/PythonProject/DFS_255/result/longvideobench_val_v/