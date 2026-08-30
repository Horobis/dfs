import gc
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import clip
import torch
import json
from decord import VideoReader, cpu
from PIL import Image

from tqdm import tqdm

sys.path.append('/mnt/data_A/zhuyan/PythonProject/Long-CLIP')
# 导入Long-CLIP模型
from model import longclip

# 设置路径
ssh_perfix="/mnt/data_A/zhuyan"
json_dir = f'{ssh_perfix}/DataSet/uniform_l/Dataset_JSON'
mlvu_clip_feat_dir = f"{ssh_perfix}/DataSet/uniform_l/MLVU_clip_256_features"
video_mme_clip_feat_dir = f"{ssh_perfix}/DataSet/uniform_l/video_mme_clip_256_features"
LongVideoBench_clip_feat_dir = f"{ssh_perfix}/DataSet/uniform_l/LongVideoBench_clip_256_features"
# 创建路径目录
os.makedirs(json_dir, exist_ok=True)
os.makedirs(mlvu_clip_feat_dir, exist_ok=True)
os.makedirs(video_mme_clip_feat_dir, exist_ok=True)
os.makedirs(LongVideoBench_clip_feat_dir, exist_ok=True)

# 加载模型（使用半精度减少内存）
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model_name = "/mnt/data_A/zhuyan/HugModel/LongCLIP-L/longclip-L.pt"
clip_model, clip_preprocess = longclip.load(clip_model_name, device=device)




def load_256_frames(video_path):
    """

    :param video_path: 视频路径
    :return: video_frames：抽取的视频帧
    indices：抽取的视频帧下标
    frames_len：原始视频帧数量
    """
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    frames_len = len(vr)

    step = frames_len / 256
    indices = []
    for i in range(256):
        # 计算当前位置的浮点下标，四舍五入为整数
        index = round(i * step)
        # 确保下标不越界（极端情况：最后一个位置可能等于数组长度，需修正）
        index = min(index, frames_len - 1)
        indices.append(index)

    frames = vr.get_batch(indices).asnumpy()  # shape: (N, H, W, 3)
    video_frames = [Image.fromarray(f).resize((896,504), Image.Resampling.LANCZOS) for f in frames]
    return video_frames, indices, frames_len

def load_512_frames(video_path):
    """

    :param video_path: 视频路径
    :return: video_frames：抽取的视频帧
    indices：抽取的视频帧下标
    frames_len：原始视频帧数量
    """
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    frames_len = len(vr)

    step = frames_len / 512
    indices = []
    for i in range(512):
        # 计算当前位置的浮点下标，四舍五入为整数
        index = round(i * step)
        # 确保下标不越界（极端情况：最后一个位置可能等于数组长度，需修正）
        index = min(index, frames_len - 1)
        indices.append(index)

    frames = vr.get_batch(indices).asnumpy()  # shape: (N, H, W, 3)
    video_frames = [Image.fromarray(f).resize((896,504), Image.Resampling.LANCZOS) for f in frames]
    return video_frames, indices, frames_len


def extract_clip_feats(frames, batch_size=8):
    features_list = []

    with torch.no_grad():
        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i:i + batch_size]
            processed = torch.stack([clip_preprocess(f) for f in batch_frames]).to(device)
            feats = clip_model.encode_image(processed).float()
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-10)
            features_list.append(feats)
            del processed, feats
            torch.cuda.empty_cache()
    return torch.cat(features_list, dim=0)


def process_video_clip(video_path, save_path):
    # Step1: 抽取所有帧（或间隔帧）
    video_frames, indices, frames_len = load_256_frames(video_path)
    image_features = extract_clip_feats(video_frames)
    torch.save(image_features, save_path)

    torch.cuda.empty_cache()
    gc.collect()


def get_filename_without_extension(file_path):
    # 获取文件名（含扩展名）
    filename_with_ext = os.path.basename(file_path)
    # 去掉扩展名
    filename_without_ext = os.path.splitext(filename_with_ext)[0]
    return filename_without_ext


def extract_data(dataset, feat_dir, json_name):
    feat_json = []
    json_path = os.path.join(json_dir, json_name)
    for i, (video_path, question, answer_text, duration) in enumerate(
            tqdm(dataset, desc=f"Processing videos {json_name}", total=len(dataset))):
        # 处理视频
        # 获取视频名字
        video_id = get_filename_without_extension(video_path)
        #查看这个视频是否已经处理
        save_path = os.path.join(feat_dir, f"{video_id}.pt")
        #不存在就处理
        if os.path.isfile(save_path) is not True:
            process_video_clip(video_path, save_path)

        # feat_json.append({
        #     "video_path": video_path,
        #     "video_feat_path": save_path,
        #     "question": question,
        #     "answer": answer_text,
        #     "duration": duration,
        #     "indices": indices,
        #     "video_frame_score": video_frame_score
        # })
        # with open(json_path, "w", encoding="utf-8") as f:
        #     json.dump(feat_json, f, ensure_ascii=False, indent=4)
    print(f"保存成功:{feat_dir}")

from model_data.module_dfs_dataset import LongVideoBench_validation_Dataset,Video_MME_Dataset
if __name__ == '__main__':
    #加载数据集
    print("---------------开始提取特征-------------")
    # print("---------------MLVU-------------")
    # extract_data(MLVU_Dataset(), mlvu_clip_feat_dir, "MLVU_256_features.json")
    print("---------------Video_MME-------------")
    extract_data(Video_MME_Dataset(), video_mme_clip_feat_dir, "Video_MME_256_features.json")
    print("---------------LongVideoBench Test-------------")
    extract_data(LongVideoBench_validation_Dataset(), LongVideoBench_clip_feat_dir,"LongVideoBench_val_features.json")
