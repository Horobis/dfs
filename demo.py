from model_structure import DynamicFrameSelector
from model_data.module_dfs_dataset import LongVideoBench_validation_Dataset, custom_feat_collate_fn

from torch.utils.data import DataLoader
if __name__ == '__main__':
    path = "/mnt/data_A/zhuyan/HugModel/Long-CLIP/checkpoints/longclip-L.pt"
    model = DynamicFrameSelector(clip_model_name=path,active_dims=[1,1,1,1,1])
    dataset = LongVideoBench_validation_Dataset()

    train_loader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=2, collate_fn=custom_feat_collate_fn
    )
    for video_path, question, answer, duration in train_loader:
        outputs = model(video_path, question)
        print( outputs)
        # print(video_path)
        break