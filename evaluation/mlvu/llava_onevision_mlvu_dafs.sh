export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DECORD_EOF_RETRY_MAX=40960
export VIDEO_READER_BACKEND=torchvision
#export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
#export TORCHCODEC_DISABLE=1
export FORCE_QWENVL_VIDEO_READER=decord
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

accelerate launch --num_processes 1 --gpu_ids 6 --main_process_port 8000 -m lmms_eval \
    --model llava_onevision_dasf \
    --model_args pretrained=/mnt/data_A/zhuyan/HugModel/LLaVA-Video-7B-Qwen2,dfs_mode=True,conv_template=qwen_1_5 \
    --task mlvu_dev \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix llava_onevision_7b_mlvu_v \
    --output_path /mnt/data_A/zhuyan/PythonProject/DFS_255/result/mlvu/