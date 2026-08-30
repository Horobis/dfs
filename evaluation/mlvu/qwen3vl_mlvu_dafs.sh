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
    --model qwen3_vl_dafs \
    --model_args pretrained=/mnt/data_A/zhuyan/HugModel/Qwen/Qwen3-VL-8B-Instruct,max_pixels=151200,min_pixels=143360,max_pixels=151200 \
    --tasks mlvu_dev \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix qwen3_vl_dfs_4b_mlvu_v \
    --output_path /mnt/data_A/zhuyan/PythonProject/DAFS/result/mlvu/