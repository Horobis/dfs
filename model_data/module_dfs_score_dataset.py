import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.data import Dataset
import torch
import json
import csv
from torch.utils.data import DataLoader

#保存json的路径
FEATURE_SAVE_JSON_DIR = "/mnt/data_A/zhuyan/DataSet/Dataset_JSON/"
IDX_SCORE_SAVE_JSON_DIR = "/mnt/data_A/zhuyan/DataSet/Video_Frame_Score/uniform"


Video_MME_FEATURE_SAVE_DIR = "/mnt/data_A/zhuyan/DataSet/video_mme_clip_features_low"
LongVideoBench_FEATURE_SAVE_DIR = "/mnt/data_A/zhuyan/DataSet/LongVideoBench_clip_features_low"

#225服务器视频路径
Video_MME_225_base_video_path = '/mnt/data_A/zhuyan/Dataset/Video-MME/videos/data'
LongVideoBench_225_base_video_path = '/mnt/data_A/zhuyan/Dataset/LongVideoBench/videos'
MLVU_225_base_video_path = '/mnt/data_A/zhuyan/Dataset/MLVU/video/'


def custom_feat_collate_fn(batch):
    tag, video_paths, question, answer, duration, indices, video_frame_score = zip(*batch)
    return tuple(tag), tuple(video_paths), tuple(question), tuple(answer), tuple(duration), tuple(
        indices), torch.Tensor(video_frame_score)


class MLVU_CLIP_idx_score_Dataset(Dataset):
    def __init__(self, data_file_dir=IDX_SCORE_SAVE_JSON_DIR, json_file="MLVU_idx_score.json"):
        file_path = os.path.join(data_file_dir, json_file)
        with open(file_path, "r") as json_file:
            self.data = json.load(json_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]

        question = str(row['question'])
        answer_text = str(row['answer'])
        duration = row['duration']
        video_path = row['video_path']
        indices = row['indices']
        video_frame_score = row['video_frame_score']

        return 'mlvu',video_path,question, answer_text, duration,indices,video_frame_score

class LongVideoBench_Validation_idx_score_Dataset(Dataset):
    def __init__(self, data_file_dir=IDX_SCORE_SAVE_JSON_DIR, json_file="LongVideoBench_validation_idx_score.json"):
        file_path = os.path.join(data_file_dir, json_file)
        with open(file_path, "r") as json_file:
            self.data = json.load(json_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]


        question = str(row['question'])
        answer_text = str(row['answer'])

        duration = row['duration']
        video_path = row['video_path']
        indices = row['indices']
        video_frame_score = row['video_frame_score']
        id=row['id']

        return id,'long', video_path,question, answer_text, duration,indices,video_frame_score

class Video_MME_idx_score_Dataset(Dataset):
    def __init__(self, data_file_dir=IDX_SCORE_SAVE_JSON_DIR, json_file="Video_MME_idx_score.json"):
        file_path = os.path.join(data_file_dir, json_file)
        with open(file_path, "r") as json_file:
            self.data = json.load(json_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]


        question = str(row['question'])
        answer_text = str(row['answer'])

        duration = row['duration']
        video_path = row['video_path']
        indices = row['indices']
        video_frame_score = row['video_frame_score']
        id=row['id']

        return id,'mme',video_path,question, answer_text, duration,indices,video_frame_score

if __name__ == '__main__':
    dataset=MLVU_CLIP_idx_score_Dataset()
    dataset1=LongVideoBench_Validation_idx_score_Dataset()


