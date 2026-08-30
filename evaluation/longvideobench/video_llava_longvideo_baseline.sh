export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

accelerate launch --num_processes 1 --main_process_port 8000 -m lmms_eval \
    --model video_llava \
    --model_args pretrained=/mnt/data_A/zhuyan/HugModel/Video-LLaVA-7B-hf,num_frames=8,max_pixels=151200\
    --task longvideobench_val_v \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix video_llava_7b_longvideobench_val_v \
    --output_path /mnt/data_A/zhuyan/PythonProject/DFS_255/result/longvideobench/