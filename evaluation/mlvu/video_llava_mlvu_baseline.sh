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
    --model video_llava \
    --force_simple \
    --model_args pretrained=/mnt/data_A/zhuyan/HugModel/Video-LLaVA-7B-hf,max_frames_num=32 \
    --task mlvu_dev \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix video_llava_7b_mlvu_dev \
    --output_path /mnt/data_A/zhuyan/PythonProject/DAFS/result/mlvu/