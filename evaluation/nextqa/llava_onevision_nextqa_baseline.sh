export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

accelerate launch --num_processes 1 --main_process_port 8000 -m lmms_eval \
    --model llava_onevision \
    --model_args pretrained=/mnt/data_A/zhuyan/HugModel/LLaVA-NeXT-Video-7B-Qwen2,,max_frames_num=8 \
    --task nextqa_mc_test \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix llava_onevision_7b_nextqa \
    --output_path /mnt/data_A/zhuyan/PythonProject/DFS_255/result/nextqa/