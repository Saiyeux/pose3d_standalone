"""
单视图可视化模块

在RGB原视频上叠加姿态骨架和深度标注。
"""

import cv2
import numpy as np
from typing import List, Tuple, Any


class SingleViewVisualizer:
    """
    单视图可视化类

    功能：
    - 在RGB帧上绘制人体骨架
    - 在关键点旁标注深度值
    - 根据深度渐变着色
    - 添加性能信息叠加层
    """

    # COCO 17个主要关键点索引
    MAJOR_KEYPOINTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

    # COCO 17点骨架连接定义
    SKELETON_17 = [
        (0, 1), (0, 2),      # 鼻子-眼睛
        (1, 3), (2, 4),      # 眼睛-耳朵
        (0, 5), (0, 6),      # 鼻子-肩膀
        (5, 7), (7, 9),      # 左臂
        (6, 8), (8, 10),     # 右臂
        (5, 11), (6, 12),    # 肩-髋
        (11, 13), (13, 15),  # 左腿
        (12, 14), (14, 16),  # 右腿
        (11, 12)             # 髋连接
    ]

    def __init__(
        self,
        skeleton_thickness=2,
        keypoint_radius=4,
        kpt_thr=0.3,
        depth_text_font_scale=0.4,
        depth_text_thickness=1,
        depth_text_bg_alpha=0.6
    ):
        """
        初始化可视化器

        Args:
            skeleton_thickness: 骨架线条粗细
            keypoint_radius: 关键点圆圈半径
            kpt_thr: 关键点置信度阈值
            depth_text_font_scale: 深度文本字体缩放
            depth_text_thickness: 深度文本线条粗细
            depth_text_bg_alpha: 深度文本背景透明度
        """
        self.skeleton_thickness = skeleton_thickness
        self.keypoint_radius = keypoint_radius
        self.kpt_thr = kpt_thr
        self.depth_text_font_scale = depth_text_font_scale
        self.depth_text_thickness = depth_text_thickness
        self.depth_text_bg_alpha = depth_text_bg_alpha


    def render_pose_with_depth(
        self,
        rgb_frame: np.ndarray,
        poses: List[Any],
        depth_texts: List[List[str]],
        show_all_keypoints: bool = False,
        debug: bool = False
    ) -> np.ndarray:
        """
        在RGB帧上绘制姿态和深度标注

        Args:
            rgb_frame: 原始RGB图像
            poses: 姿态列表（每个人）
            depth_texts: 每个pose的深度文本列表
            show_all_keypoints: True=显示全部133点，False=仅显示主要17点
            debug: 是否打印调试信息

        Returns:
            vis_frame: 可视化后的图像
        """
        vis_frame = rgb_frame.copy()

        if debug:
            print(f"[可视化调试] poses数量: {len(poses)}, 阈值: {self.kpt_thr}")

        for person_idx, pose in enumerate(poses):
            keypoints_2d = pose.keypoints_2d
            scores = pose.scores
            depths_text = depth_texts[person_idx] if person_idx < len(depth_texts) else []

            # 根据深度决定颜色（近=暖色，远=冷色）
            avg_depth = pose.avg_depth if hasattr(pose, 'avg_depth') else 1.5
            color = self._depth_to_color(avg_depth)

            # 1. 绘制边界框
            if hasattr(pose, 'bbox'):
                x1, y1, x2, y2 = pose.bbox
                cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)),
                            color, 2)

            # 2. 绘制骨架连线
            for idx1, idx2 in self.SKELETON_17:
                if idx1 >= len(scores) or idx2 >= len(scores):
                    continue

                if (scores[idx1] > self.kpt_thr and
                    scores[idx2] > self.kpt_thr):

                    pt1 = tuple(keypoints_2d[idx1].astype(int))
                    pt2 = tuple(keypoints_2d[idx2].astype(int))

                    # 绘制连线
                    cv2.line(vis_frame, pt1, pt2, color,
                            self.skeleton_thickness, cv2.LINE_AA)

            # 3. 绘制关键点圆圈和深度标注
            keypoints_to_show = (self.MAJOR_KEYPOINTS if not show_all_keypoints
                                else range(len(keypoints_2d)))

            drawn_count = 0
            for kpt_idx in keypoints_to_show:
                if kpt_idx >= len(scores):
                    continue

                if scores[kpt_idx] < self.kpt_thr:
                    continue

                x, y = keypoints_2d[kpt_idx]
                x_int, y_int = int(round(x)), int(round(y))

                # 绘制关键点圆圈
                cv2.circle(vis_frame, (x_int, y_int),
                          self.keypoint_radius, color, -1)
                cv2.circle(vis_frame, (x_int, y_int),
                          self.keypoint_radius + 1, (255, 255, 255), 1)
                drawn_count += 1

                # 绘制深度文本标注
                if kpt_idx < len(depths_text):
                    depth_text = depths_text[kpt_idx]
                    if depth_text:
                        self._draw_depth_text(
                            vis_frame, depth_text, (x_int, y_int),
                            kpt_idx, color
                        )

            if debug:
                print(f"  人{person_idx}: 绘制了{drawn_count}个关键点")

        return vis_frame


    def _draw_depth_text(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        keypoint_idx: int,
        base_color: Tuple[int, int, int]
    ):
        """
        优化的深度文本绘制（减少遮挡，提高可读性）

        策略：
        - 文本放在关键点右上方（偏移避免遮挡）
        - 半透明背景框提高可读性
        - 小字体，减少视觉干扰

        Args:
            frame: 目标图像
            text: 深度文本
            position: 关键点位置 (x, y)
            keypoint_idx: 关键点索引
            base_color: 基础颜色
        """
        x, y = position

        # 1. 文本偏移策略（避免遮挡关键点和骨架）
        # 根据关键点位置智能调整偏移方向
        if keypoint_idx % 2 == 0:
            offset_x, offset_y = 10, -10  # 右上
        else:
            offset_x, offset_y = -50, -10  # 左上

        text_x = x + offset_x
        text_y = y + offset_y

        # 2. 确保文本在画面内
        H, W = frame.shape[:2]
        text_x = max(5, min(W - 60, text_x))
        text_y = max(20, min(H - 5, text_y))

        # 3. 绘制半透明背景（提高可读性）
        font = cv2.FONT_HERSHEY_SIMPLEX

        (text_w, text_h), baseline = cv2.getTextSize(
            text, font, self.depth_text_font_scale, self.depth_text_thickness)

        # 背景矩形
        bg_x1 = text_x - 2
        bg_y1 = text_y - text_h - 2
        bg_x2 = text_x + text_w + 2
        bg_y2 = text_y + 2

        # 半透明黑色背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2),
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, self.depth_text_bg_alpha, frame,
                       1 - self.depth_text_bg_alpha, 0, frame)

        # 4. 绘制白色文本（高对比度）
        cv2.putText(frame, text, (text_x, text_y),
                   font, self.depth_text_font_scale, (255, 255, 255),
                   self.depth_text_thickness, cv2.LINE_AA)


    def _depth_to_color(self, depth_m: float) -> Tuple[int, int, int]:
        """
        深度到颜色的映射（BGR格式，OpenCV使用）

        0.25m-1.0m: 红色 -> 橙色 (近距离，暖色)
        1.0m-2.0m:  橙色 -> 黄色 (中等距离)
        2.0m-4.0m:  黄色 -> 绿色 (远距离)
        4.0m+:      绿色 -> 蓝色 (很远)

        Args:
            depth_m: 深度值（米）

        Returns:
            BGR颜色元组
        """
        depth_m = np.clip(depth_m, 0.25, 9.0)

        # 归一化到0-1
        norm_depth = (depth_m - 0.25) / (9.0 - 0.25)

        # 使用JET colormap
        colormap = cv2.applyColorMap(
            np.uint8([[norm_depth * 255]]), cv2.COLORMAP_JET
        )

        b, g, r = colormap[0, 0]
        return (int(b), int(g), int(r))


    def add_performance_overlay(
        self,
        frame: np.ndarray,
        fps: float,
        frame_count: int,
        num_persons: int,
        recording: bool = False
    ) -> np.ndarray:
        """
        添加性能和状态信息叠加层

        显示内容：
        - 左上角：FPS、帧数
        - 左下角：人数、录制状态

        Args:
            frame: 目标图像
            fps: 当前FPS
            frame_count: 帧数
            num_persons: 检测到的人数
            recording: 是否正在录制

        Returns:
            添加叠加层后的图像
        """
        H, W = frame.shape[:2]

        # 左上角：FPS和帧数
        info_lines = [
            f"FPS: {fps:.1f}",
            f"Frame: {frame_count}",
        ]

        y_offset = 30
        for line in info_lines:
            cv2.putText(frame, line, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 30

        # 左下角：状态信息
        status_y = H - 60
        cv2.putText(frame, f"Persons: {num_persons}", (10, status_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if recording:
            cv2.putText(frame, "[REC]", (10, status_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return frame
