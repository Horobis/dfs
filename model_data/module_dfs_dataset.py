import os
from torch.utils.data import Dataset
import torch
import json
import csv
from torch.utils.data import DataLoader
from datasets import load_dataset

MLVU_base_json_file = '/mnt/data_A/zhuyan/DataSet/MLVU/json/'
MLVU_base_video_path = '/mnt/data_A/zhuyan/DataSet/MLVU/video/'

Video_MME_path = "/mnt/data_A/zhuyan/DataSet/Video-MME"
Video_MME_base_video_path = '/mnt/data_A/zhuyan/DataSet/Video-MME/videos/data'
LongVideoBench_base_video_path = '/mnt/data_A/zhuyan/DataSet/LongVideoBench/videos'
LongVideoBench_base_path = "/mnt/data_A/zhuyan/DataSet/LongVideoBench"

def custom_feat_collate_fn(batch):
     video_path, question, answer, duration = zip(*batch)
     return tuple(video_path), tuple(question), tuple(answer), tuple(duration)

class LongVideoBench_validation_Dataset(Dataset):
    def __init__(self):
        ds = load_dataset(LongVideoBench_base_path)
        self.json_data = ds['validation']
        self.answer_path = ['option0', 'option1', 'option2', 'option3', 'option4']

    def __len__(self):
        return len(self.json_data)

    def __getitem__(self, idx):
        json_data = self.json_data[idx]

        video_path = os.path.join(LongVideoBench_base_video_path, json_data['video_path'])
        correct_choice = json_data['correct_choice']
        answer = f"{self.answer_path[correct_choice]}:" + json_data[self.answer_path[correct_choice]]

        options = [f"option{i}:{json_data[f'option{i}']}" for i in range(5)]
        question = json_data['question'] + " " + ". ".join(options) + "."
        duration = json_data['duration']
        starting_timestamp_for_subtitles = json_data['starting_timestamp_for_subtitles']
        group = json_data['duration_group']

        return video_path, question, answer, duration

def get_json_data():
    json_data = []
    video_path_dict = {}
    for root, dirs, files in os.walk(MLVU_base_json_file):
        for i, file in enumerate(files):

            if file.startswith("8") or file.startswith("9"):
                continue

            json_file = os.path.join(root, file)
            with open(json_file, "r") as json_file:
                json_data_temp = json.load(json_file)
            video_path_dict[json_data_temp[0]['question_type']] = file[:-5]
            json_data.extend(json_data_temp)
    return json_data, video_path_dict


class MLVU_Dataset(Dataset):

    def __init__(self, json_file=None, video_path_dict=None):

        if json_file is None:
            json_file, _ = get_json_data()
        if video_path_dict is None:
            _, video_path_dict = get_json_data()
        self.json_data = json_file
        self.video_path_dict = video_path_dict

    def __len__(self):
        return len(self.json_data)

    def __getitem__(self, idx):
        idx_data = self.json_data[idx]
        temp_path = os.path.join(MLVU_base_video_path, self.video_path_dict[idx_data['question_type']])
        video_path = os.path.join(temp_path, idx_data['video'])
        question = idx_data['question'] + "candidate:" + " ".join(idx_data['candidates'])
        answer = idx_data['answer']
        duration = idx_data['duration']

        return video_path, question, answer, duration



class LongVideoBench_test_Dataset(Dataset):
    def __init__(self):
        ds = load_dataset(LongVideoBench_base_path)
        self.json_data = ds['test']
        self.answer_path = ['option0', 'option1', 'option2', 'option3', 'option4']

    def __len__(self):
        return len(self.json_data)

    def __getitem__(self, idx):
        json_data = self.json_data[idx]

        video_path = os.path.join(LongVideoBench_base_video_path, json_data['video_path'])
        correct_choice = json_data['correct_choice']
        answer = f"{self.answer_path[correct_choice]}:" + json_data[self.answer_path[correct_choice]]

        options = [f"option{i}:{json_data[f'option{i}']}" for i in range(5)]
        question = json_data['question'] + " " + ". ".join(options) + "."
        duration = json_data['duration']
        starting_timestamp_for_subtitles = json_data['starting_timestamp_for_subtitles']
        group = json_data['duration_group']

        return video_path, question, answer,duration

class Video_MME_Dataset(Dataset):
    def __init__(self):
        ds = load_dataset(Video_MME_path)
        self.json_data = ds['test']
        self.answer_path = {'A': 0, 'B': 1, 'C': 2, 'D': 3}

    def __len__(self):
        return len(self.json_data)

    def __getitem__(self, idx):
        json_data = self.json_data[idx]

        video_path = os.path.join(Video_MME_base_video_path, json_data['videoID']) + ".mp4"

        question = json_data['question'] + "  options: " + "  ".join(json_data['options'])

        answer_choice = json_data['answer']
        true_indices = self.answer_path[answer_choice]
        answer = json_data['options'][true_indices]
        duration = json_data['duration']

        return video_path, question, answer, duration

if __name__ == '__main__':
    ds = load_dataset(LongVideoBench_base_path)
    # kwargs={'validation':'include_frame_idx.json'}
    # dataset = load_dataset(
    #     path=LongVideoBench_base_path,
    #     data_files=kwargs,
    #     download_mode="force_redownload"
    # )
    print(ds['validation'][2])
    # print("-"*30)
    # print(dataset['validation'][0])
    # ds=Video_MME_Dataset()
    # print(ds[0])