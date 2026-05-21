import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import copy
from ultralytics import YOLO
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.utils.loss import v8PoseLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils import RANK

# ======================================================================================
# 1. 四边形几何 Loss 计算 (上下边缘平行)
# ======================================================================================
def calculate_quadrilateral_loss(kpts, device):
    """
    计算四边形的上下边缘平行 Loss
    因为是双类别，传进来的 kpts 形状是 [N, 4, 2]，这4个点一定是 [p1, p2, p3, p4]
    """
    if kpts.shape[0] == 0:
        return torch.tensor(0.0, device=device)

    px, py = kpts[..., 0], kpts[..., 1]
    eps = 1e-7
    
    # 直接提取 0,1,2,3 四个点
    p1_x, p1_y = px[:, 0], py[:, 0]
    p2_x, p2_y = px[:, 1], py[:, 1]
    p3_x, p3_y = px[:, 2], py[:, 2]
    p4_x, p4_y = px[:, 3], py[:, 3]

    # 上边缘: p1 -> p2
    v_top_x = p2_x - p1_x
    v_top_y = p2_y - p1_y
    
    # 下边缘: p4 -> p3
    v_bot_x = p3_x - p4_x
    v_bot_y = p3_y - p4_y

    # 余弦相似度
    dot = v_top_x * v_bot_x + v_top_y * v_bot_y
    norm_top = torch.sqrt(v_top_x.pow(2) + v_top_y.pow(2)) + eps
    norm_bot = torch.sqrt(v_bot_x.pow(2) + v_bot_y.pow(2)) + eps
    cos_sim = dot / (norm_top * norm_bot)
    
    return (1.0 - cos_sim).mean()


# ======================================================================================
# 2. 自定义 双类别 几何 Loss 类
# ======================================================================================
class DualRATDPGeometricLoss(v8PoseLoss):
    def __init__(self, model):
        super().__init__(model)
        self.geo_loss_gain = 0.05

        # 🔥 极其关键：因为每个类别现在只有 4 个点，这里必须是 4！
        self.sigmas = torch.ones(4, device=self.device) * 0.05 

    def __call__(self, preds, batch):
        loss = torch.zeros(5, device=self.device)
        feats, pred_kpts = preds if isinstance(preds[0], list) else preds[1]
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_kpts = pred_kpts.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        batch_idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)
        loss[3] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[4] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
            keypoints = batch["keypoints"].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
            )

            # --- 🔥 双类别 几何约束分离 ---
            fg_pred_kpts = pred_kpts[fg_mask]
            fg_cls_ids = target_scores[fg_mask].argmax(dim=1)

            # 1. 提取 Peg 并计算平行 Loss
            mask_peg = (fg_cls_ids == 0)
            if mask_peg.sum() > 0:
                loss[1] += calculate_quadrilateral_loss(fg_pred_kpts[mask_peg], self.device) * self.geo_loss_gain

            # 2. 提取 Hole 并计算平行 Loss
            mask_hole = (fg_cls_ids == 1)
            if mask_hole.sum() > 0:
                loss[1] += calculate_quadrilateral_loss(fg_pred_kpts[mask_hole], self.device) * self.geo_loss_gain

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.pose
        loss[2] *= self.hyp.kobj
        loss[3] *= self.hyp.cls
        loss[4] *= self.hyp.dfl

        return loss * batch_size, loss.detach()

class DualRATDPTrainer(PoseTrainer):
    def get_loss(self, loss_name=None):
        return DualRATDPGeometricLoss(self.model)

if __name__ == '__main__':
    model = YOLO("yolo11m-pose.pt")

    args = dict(
        model="yolo11m-pose.pt",
        project=r"D:\Yolopose+\ratdp_project\Training_Results",
        # ⚠️ 确保这个 data.yaml 里写的是双类别和 [4, 3] !
        data=r"D:\Yolopose+\ratdp_project\data\real_world\yolotrain\data.yaml", 
        
        epochs=300,
        imgsz=640,
        batch=16,
        workers=4,
        name="ratdp_dual_class_parallel_loss",
        device=0,
        val=True, 
    )

    print("🚀 Starting Dual-Class RATDP training with Parallelism Loss...")
    trainer = DualRATDPTrainer(overrides=args)
    trainer.train()