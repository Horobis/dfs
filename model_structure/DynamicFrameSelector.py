import gc
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.nn.functional as F
import heapq
import math
from torchvision import transforms
from process_data.extract_clip_256_feat import load_256_frames, load_512_frames
from torch.utils.data import DataLoader
from utils.GPUMemory import GPUMemoryMonitor

sys.path.append('/mnt/data_A/zhuyan/HugModel/Long-CLIP')
import numpy as np
# 导入Long-CLIP模型
from model import longclip


# 使用最大内存使用为：0.84 GB,总内存为：1.74 GB（只跑一次）

class ResidualMLPBlock(nn.Module):
    def __init__(self, dim, hidden_dim=None, dropout=0.0, residual_scale=0.1):
        """
        dim: 输入/输出维度（残差要相加，所以一致）
        hidden_dim: 中间隐层维度（默认等于 dim）
        residual_scale: 残差缩放，避免刚开始把特征破坏太严重
        """
        super().__init__()
        if hidden_dim is None:
            hidden_dim = dim

        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm = nn.LayerNorm(dim)
        self.residual_scale = residual_scale

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = residual + self.residual_scale * out
        out = self.norm(out)
        return out


class DynamicFrameSelector(nn.Module):

    def __init__(self, clip_model_name="/mnt/data_A/zhuyan/HugModel/Long-CLIP/checkpoints/longclip-L.pt",
                 min_k=8, max_k=32, hidden_dim=512,
                 tau=0.8,
                 device='cuda:0',
                 active_dims=[1, 1, 1, 1],
                 dy_k=False):
        super().__init__()
        self.min_k = min_k
        self.max_k = max_k
        self.tau = tau  # 分辨率阈值
        self.device = device
        self.clip_model, self.clip_preprocess = longclip.load(clip_model_name, device=device)
        self.active_dims = active_dims
        self.dy_k = dy_k

        self.image_dim, self.text_dim = self.get_clip_output_dim()  # 根据clip模型获取输出维度

        self.clip_model.eval()
        # 冻结CLIP参数
        for param in self.clip_model.parameters():
            param.requires_grad = False

        # 可学习的对齐矩阵
        # 帧重要性预测器
        self.importance_predictor = nn.Sequential(
            ResidualMLPBlock(self.image_dim, hidden_dim),
            nn.ReLU(),
            ResidualMLPBlock(self.image_dim, hidden_dim),
            nn.Linear(self.image_dim, 1)
        )

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(self.image_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, self.image_dim, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.score_mlp = nn.Sequential(
            nn.Linear(self.image_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden_dim),  # Batch Normalization 层
            nn.Dropout(0.2),  # Dropout 防止过拟合
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)  # 输出一个标量分数
        )

        self.score_fuser = nn.Sequential(
            nn.Linear(4 + self.image_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1)
        )

        self.to(self.device)

    def get_clip_output_dim(self):
        # 加载CLIP模型

        # 获取图像输出维度
        if hasattr(self.clip_model, 'visual'):
            image_dim = self.clip_model.visual.output_dim
        else:
            image_dim = None

        # 获取文本输出维度
        if hasattr(self.clip_model, 'text_projection'):
            text_dim = self.clip_model.text_projection.shape[1]
        else:
            text_dim = None

        return image_dim, text_dim

    def get_text_embedding(self, text_queries, max_len=75):
        text_queries = list(text_queries)
        # batch_embeddings = []
        #
        # for question in text_queries:
        #     text = longclip.tokenize([question]).to(self.device)
        #     text_features = self.clip_model.encode_text(text).float()
        #     batch_embeddings.append(text_features)

        text = longclip.tokenize(text_queries).to(self.device)
        text_features = self.clip_model.encode_text(text).float()
        text_features = text_features.unsqueeze(1)

        return text_features

    def extract_clip_features(self, frames, batch_size=8):
        features_list = []

        with torch.no_grad():
            for i in range(0, len(frames), batch_size):
                batch_frames = frames[i:i + batch_size]
                processed = torch.stack([self.clip_preprocess(f) for f in batch_frames]).to(self.device)
                feats = self.clip_model.encode_image(processed).float()
                feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-10)
                features_list.append(feats)
                del processed, feats
                torch.cuda.empty_cache()
        return torch.cat(features_list, dim=0)

    def get_video_frames_features(self, video_paths):
        """

        :param video_paths: 视频路径
        :return:
        """

        videos_frames_features = []
        videos_frames = []
        videos_indices = []
        videos_frames_len = []

        for video_path in video_paths:
            #每个帧率选一帧A
            # video_frames, indices, frames_len = load_256_frames(video_path)
            video_frames, indices, frames_len = load_512_frames(video_path)

            frame_features = self.extract_clip_features(video_frames).to(self.device)
            videos_frames_features.append(frame_features)
            videos_frames.append(video_frames)
            videos_indices.append(indices)
            videos_frames_len.append(frames_len)

        return videos_frames_features, videos_frames, videos_indices, videos_frames_len

    def getSemanticRelevance(self, video_features, text_features):
        text_mean = text_features.mean(dim=1)  # (B,512)
        text_mean = text_mean.unsqueeze(1).expand(-1, video_features.shape[1], -1)  # (B,T,512)
        sem_sim = F.cosine_similarity(video_features, text_mean, dim=-1)
        sem_sim = (sem_sim + 1) / 2
        sem_sim = torch.sigmoid(sem_sim)
        return sem_sim  #(B,T)

    def getTemporalCoherence(self, video_features):
        frame_diff = torch.norm(video_features[:, 1:] - video_features[:, :-1], dim=-1)

        # 计算每帧序列的95%分位数
        p95 = torch.quantile(frame_diff, 0.95, dim=-1, keepdim=True)

        # 归一化处理
        normalized = torch.clamp(frame_diff / (p95 + 1e-6), 0, 1)

        # 计算分数
        temp_score = 1 - normalized

        # 补回第一帧，使用ones_like保持维度一致
        first_frame_ones = torch.ones_like(temp_score[:, :1])
        frame_diff_scores = torch.cat([first_frame_ones, temp_score], dim=1)
        frame_diff_scores = torch.sigmoid(frame_diff_scores)
        return frame_diff_scores

    def getProbabilistics(self, videos_frames_features, videos_texts_embedding):
        base_scores = []
        for x, y in zip(videos_frames_features, videos_texts_embedding):
            logits_per_text = y @ x.T
            probs = (logits_per_text / self.tau).softmax(dim=1)[0]

            probs = (probs - probs.min()) / (probs.max() - probs.min() + 1e-6)
            base_scores.append(probs)
        base_scores = torch.stack(base_scores)
        return base_scores

    def get_fusion_scores(self, video_features, text_features):
        """
        video_features: (B, T, D)
        text_features:  (B, L, D)  # L可以是1或文本token数
        return: (B, T)
        """
        B, T, D = video_features.shape

        # 1) 对文本序列求均值 -> (B, D)
        text_mean = text_features.mean(dim=1)

        # 2) 广播到每一帧 -> (B, T, D)
        text_expanded = text_mean.unsqueeze(1).expand(B, T, D)

        # 3) 拼接 -> (B, T, 2D)
        fused = torch.cat([video_features, text_expanded], dim=-1)

        # 4) 送入 MLP（先摊平 B 和 T）
        fused_flat = fused.reshape(B * T, 2 * D)  # (B*T, 2D)
        scores_flat = self.score_mlp(fused_flat).squeeze(-1)  # (B*T,)

        # 5) reshape 回 (B, T)
        fuse_scores = scores_flat.reshape(B, T)
        fuse_scores = torch.sigmoid(fuse_scores)
        return fuse_scores

    def get_total_scores(self, videos_texts_embedding, videos_sem_sim, videos_diff_scores,
                         fusion_scores, base_scores):
        B, T = videos_sem_sim.shape
        score_vec = torch.stack([
            videos_sem_sim * self.active_dims[0],
            videos_diff_scores * self.active_dims[1],
            fusion_scores * self.active_dims[2],
            base_scores * self.active_dims[3]
        ], dim=-1)  # (B, T, 5)

        """Z-score标准化，补充边界处理"""
        mean = score_vec.mean(dim=1, keepdim=True)
        std = score_vec.std(dim=1, keepdim=True)
        # 处理std=0的情况：std=0时，该维度置0（避免除以0，且不影响其他维度）
        std = torch.where(std < 1e-6, torch.ones_like(std) * 1e-6, std)
        score_vec = (score_vec - mean) / std
        text_mean = videos_texts_embedding.mean(dim=1)
        text_expand = text_mean.unsqueeze(1).expand(B, T, -1)
        # 步骤5：拼接score + text
        fusion_input = torch.cat([score_vec, text_expand], dim=-1)  # (B, T, 5+D)

        # 步骤6：摊平适配BatchNorm1d
        fusion_input_flat = fusion_input.reshape(B * T, -1)  # (B*T, 5+D)

        # 步骤7：MLP预测（score_fuser无Sigmoid）
        final_scores_flat = self.score_fuser(fusion_input_flat).squeeze(-1)  # (B*T,)

        # 步骤8：恢复维度+单次Sigmoid归一化
        final_scores = final_scores_flat.reshape(B, T)
        final_scores = torch.sigmoid(final_scores)
        return final_scores

    def calculate_dynamic_k(self, total_scores, frame_len,
                            t1=0.8,
                            t2=-100.0,
                            max_depth=5,
                            min_seg_len=2):
        # scores = np.asarray(total_scores, dtype=float)
        scores = total_scores.detach().cpu().numpy()
        if frame_len == 0 or self.max_k <= 0:
            return []
        k = min(self.max_k, frame_len)

        s_min, s_max = scores.min(), scores.max()
        if s_max > s_min:
            norm_scores = (scores - s_min) / (s_max - s_min)
        else:
            norm_scores = np.zeros_like(scores)

        leaves = []

        def recurse(l, r, depth):
            seg_len = r - l
            seg = norm_scores[l:r]
            if seg_len <= min_seg_len or depth >= max_depth:
                leaves.append((l, r, depth))
                return

            mean = float(np.mean(seg))
            std = float(np.std(seg))

            # 原思路：看 top-n 与均值差距
            n_top = min(k, seg_len)
            top_local_idx = heapq.nlargest(n_top, range(seg_len), key=lambda i: seg[i])
            top_scores = [seg[i] for i in top_local_idx]
            mean_diff = float(np.mean(top_scores) - mean)

            # 满足“足够显著”就不再切
            if (mean_diff > t1) and (std > t2):
                leaves.append((l, r, depth))
                return

            # 否则二分继续
            mid = (l + r) // 2
            if mid == l or mid == r:  # 防止极端情况下死递归
                leaves.append((l, r, depth))
                return
            recurse(l, mid, depth + 1)
            recurse(mid, r, depth + 1)

        recurse(0, frame_len, 0)

        # 2) 在每个叶子段里按深度分配配额，取top
        #    参考你原始做法: quota ~ k / 2^depth
        candidate = []
        for l, r, depth in leaves:
            seg_len = r - l
            quota = max(1, int(k / (2 ** depth)))  # 保底至少1
            quota = min(quota, seg_len)

            local_idx = heapq.nlargest(
                quota,
                range(seg_len),
                key=lambda i: norm_scores[l + i]
            )
            global_idx = [l + i for i in local_idx]
            candidate.extend(global_idx)

        # 去重（不同叶子一般不会重叠，这里保险）
        candidate = list(dict.fromkeys(candidate))

        # 3) 调整到“恰好 k 帧”
        if len(candidate) > k:
            # 候选过多：按分数保留前k
            candidate = heapq.nlargest(k, candidate, key=lambda idx: norm_scores[idx])
        elif len(candidate) < k:
            # 候选不足：从剩余里补最高分
            cand_set = set(candidate)
            remain = [i for i in range(frame_len) if i not in cand_set]
            need = k - len(candidate)
            supplement = heapq.nlargest(need, remain, key=lambda idx: norm_scores[idx])
            candidate.extend(supplement)

        # 最后按时间顺序返回（帧索引升序）
        selected_idx_sorted = sorted(candidate)
        return selected_idx_sorted

    def get_Topk_idx(self, total_all_scores, frames_len):
        total_all_scores = [total_scores for total_scores in total_all_scores]
        videos_topk_idx = []
        for total_scores, frame_len in zip(total_all_scores, frames_len):
            # 动态选择Top-K帧
            if self.dy_k:
                topk_idx = self.calculate_dynamic_k(total_scores, frame_len)
            else:
                topk = self.max_k

                topk_idx = torch.topk(total_scores, k=topk).indices.tolist()
                topk_idx = sorted(topk_idx)
            videos_topk_idx.append(topk_idx)
        return videos_topk_idx

    def get_videos_selected_frames(self, videos_frames, videos_topk_idx):
        videos_selected_frames = []
        for video_frames, topk_idx in zip(videos_frames, videos_topk_idx):
            selected_frames = [video_frames[i] for i in topk_idx]
            videos_selected_frames.append(selected_frames)
        return videos_selected_frames

    def videos_multi_resolution_adaptive(self, videos_topk_idx, videos_scores):

        videos_resolutions = []
        total_all_scores = [total_scores for total_scores in videos_scores]
        for topk_idx, base_score in zip(videos_topk_idx, total_all_scores):

            if isinstance(base_score, torch.Tensor):
                base_score = base_score[topk_idx]
            else:
                base_score = torch.tensor([base_score[i] for i in topk_idx])
            base_score = (base_score - base_score.min()) / (base_score.max() - base_score.min() + 1e-8)
            adaptive_tau = torch.quantile(base_score, 0.35).item()

            resolutions = []
            indices = []
            for i in range(len(topk_idx)):
                if base_score[i].item() > adaptive_tau:
                    resolutions.append("high")
                else:
                    resolutions.append("low")
                indices.append(i)
            # 取出对应的 frames
            videos_resolutions.append(resolutions)

        return videos_resolutions

    def get_select_indices(self, videos_indices, videos_topk_idx):
        select_indices = []
        for indices_list, topk_indices in zip(videos_indices, videos_topk_idx):
            selected = [indices_list[idx] for idx in topk_indices]
            select_indices.append(selected)
        return select_indices

    def get_select_scores(self,videos_total_scores, videos_topk_idx):
        select_scores = []
        for total_scores, topk_indices in zip(videos_total_scores, videos_topk_idx):
            selected = [total_scores[idx] for idx in topk_indices]
            select_scores.append(selected)
        return select_scores


    def forward(self, video_paths, text_queries):
        """

        :param video_paths: 视频路径列表
        :param text_queries: 视频查询文本列表
        :return:
        """
        try:
            # 提取文本查询特征
            videos_texts_embedding = self.get_text_embedding(text_queries)  #list[Tensor(1,512)]
            # 提取初始帧特征
            videos_frames_features, videos_frames, videos_indices, videos_frames_len = self.get_video_frames_features(video_paths)
            videos_frames_features = torch.stack(videos_frames_features, dim=0)

            # 1 计算相似度得分
            videos_sem_sim = self.getSemanticRelevance(videos_frames_features, videos_texts_embedding)
            # 2 时序连贯性得分
            videos_diff_scores = self.getTemporalCoherence(videos_frames_features)
            # 3 基础得分
            base_scores = self.getProbabilistics(videos_frames_features, videos_texts_embedding)
            # 4 图像文本融合分数
            fusion_scores = self.get_fusion_scores(videos_frames_features, videos_texts_embedding)

            # 融合分数相加
            videos_total_scores = self.get_total_scores(videos_texts_embedding, videos_sem_sim, videos_diff_scores,
                                                        fusion_scores, base_scores)

            videos_indices_len = [len(i) for i in videos_indices]

            #获取每个视频的topk索引
            videos_topk_idx = self.get_Topk_idx(videos_total_scores, videos_indices_len)

            # 获取选择帧
            videos_selected_frames = self.get_videos_selected_frames(videos_frames, videos_topk_idx)

            # 多分辨率自适应
            videos_resolutions = self.videos_multi_resolution_adaptive(videos_topk_idx, videos_total_scores)

            # 获取选择帧索引
            select_indices = self.get_select_indices(videos_indices, videos_topk_idx)
            #获取选择帧的分数
            select_scores = self.get_select_scores(videos_total_scores, videos_topk_idx)

            torch.cuda.empty_cache()
            gc.collect()
            outputs = {
                "videos_frames_features": videos_frames_features,
                "videos_texts_embedding": videos_texts_embedding,
                "videos_selected_frames": videos_selected_frames,
                "videos_resolutions": videos_resolutions,
                "videos_topk_idx": select_indices,
                "videos_frames_len": videos_frames_len,
                "videos_total_scores": select_scores
            }
            return outputs
        except Exception as e:
            print(f"An error occurred: {e}")
            torch.cuda.empty_cache()
            gc.collect()
            raise


from model_data.module_dfs_dataset import LongVideoBench_validation_Dataset, custom_feat_collate_fn

if __name__ == '__main__':
    path = "/mnt/data_A/zhuyan/HugModel/Long-CLIP/checkpoints/longclip-L.pt"
    model = DynamicFrameSelector(clip_model_name=path, active_dims=[1, 1, 1, 1])
    dataset = LongVideoBench_validation_Dataset()

    train_loader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=2, collate_fn=custom_feat_collate_fn
    )
    for video_path, question, answer, duration in train_loader:
        outputs = model(video_path, question)
        print(outputs)
        # print(video_path)
        break
