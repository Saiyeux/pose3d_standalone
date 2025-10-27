"""
实时深度查询模块

提供高效的批量关键点深度查询功能，支持邻域平滑和格式化输出。
"""

import numpy as np
from typing import Tuple, List


class RealtimeDepthQuery:
    """
    实时深度查询类

    功能：
    - 批量查询关键点深度值
    - 5x5邻域中值滤波
    - 深度值格式化（米/厘米）
    - 无效值处理
    """

    def __init__(
        self,
        min_score_threshold=0.3,
        neighborhood_size=5,
        use_median=True,
        depth_valid_range=(0.25, 9.0)
    ):
        """
        初始化深度查询器

        Args:
            min_score_threshold: 最小置信度阈值，低于此值不查询深度
            neighborhood_size: 邻域大小（奇数），用于平滑
            use_median: True使用中值，False使用均值
            depth_valid_range: 有效深度范围（米）
        """
        self.min_score_threshold = min_score_threshold
        self.neighborhood_size = neighborhood_size
        self.half_size = neighborhood_size // 2
        self.use_median = use_median
        self.depth_min, self.depth_max = depth_valid_range


    def query_keypoint_depths(
        self,
        keypoints_2d: np.ndarray,  # (N, 2) 像素坐标
        depth_image: np.ndarray,   # (H, W) uint16
        scores: np.ndarray,        # (N,) 置信度
        depth_scale: float = 0.00025
    ) -> Tuple[np.ndarray, List[str]]:
        """
        批量查询关键点深度

        Args:
            keypoints_2d: 关键点2D坐标 (N, 2)，格式为 (x, y)
            depth_image: 深度图 (H, W)，单位为毫米（uint16）
            scores: 关键点置信度 (N,)
            depth_scale: 深度缩放因子，L515默认为0.00025

        Returns:
            depths: (N,) 深度值（米），无效为np.nan
            depth_texts: List[str] 格式化的深度字符串 ["1.25m", "0.85m", ...]
        """
        N = len(keypoints_2d)
        depths = np.full(N, np.nan, dtype=np.float32)
        depth_texts = []

        H, W = depth_image.shape

        for i, (x, y) in enumerate(keypoints_2d):
            # 1. 检查置信度
            if scores[i] < self.min_score_threshold:
                depth_texts.append("")
                continue

            # 2. 检查边界
            x_int, y_int = int(round(x)), int(round(y))
            if not (0 <= x_int < W and 0 <= y_int < H):
                depth_texts.append("")
                continue

            # 3. 邻域深度查询
            depth_m = self._query_single_point(
                depth_image, x_int, y_int, depth_scale, H, W
            )

            if depth_m is None:
                depth_texts.append("")
                continue

            # 4. 范围检查（L515有效范围）
            if not (self.depth_min <= depth_m <= self.depth_max):
                depth_texts.append("")
                continue

            depths[i] = depth_m

            # 5. 格式化显示文本
            depth_text = self._format_depth(depth_m)
            depth_texts.append(depth_text)

        return depths, depth_texts


    def _query_single_point(
        self,
        depth_image: np.ndarray,
        x: int,
        y: int,
        depth_scale: float,
        H: int,
        W: int
    ) -> float:
        """
        查询单个点的深度（带邻域平滑）

        Args:
            depth_image: 深度图
            x, y: 像素坐标
            depth_scale: 缩放因子
            H, W: 图像尺寸

        Returns:
            深度值（米），无效返回None
        """
        # 计算邻域范围
        x_start = max(0, x - self.half_size)
        x_end = min(W, x + self.half_size + 1)
        y_start = max(0, y - self.half_size)
        y_end = min(H, y + self.half_size + 1)

        # 提取邻域
        depth_patch = depth_image[y_start:y_end, x_start:x_end]

        # 过滤无效深度（0值）
        valid_depths = depth_patch[depth_patch > 0]

        if len(valid_depths) == 0:
            return None

        # 使用中值或均值
        if self.use_median:
            depth_raw = np.median(valid_depths)
        else:
            depth_raw = np.mean(valid_depths)

        # 转换单位
        depth_m = depth_raw * depth_scale

        return depth_m


    def _format_depth(self, depth_m: float) -> str:
        """
        格式化深度值为字符串

        Args:
            depth_m: 深度值（米）

        Returns:
            格式化字符串，如 "1.25m" 或 "85cm"
        """
        if depth_m < 1.0:
            # 小于1米，显示厘米
            return f"{depth_m*100:.0f}cm"
        else:
            # 大于等于1米，显示米
            return f"{depth_m:.2f}m"


    def query_keypoint_depths_vectorized(
        self,
        keypoints_2d: np.ndarray,
        depth_image: np.ndarray,
        scores: np.ndarray,
        depth_scale: float = 0.00025
    ) -> Tuple[np.ndarray, List[str]]:
        """
        向量化批量查询（高性能版本）

        仅查询中心点，不做邻域平滑，速度更快但可能不够鲁棒

        Args:
            同 query_keypoint_depths

        Returns:
            同 query_keypoint_depths
        """
        N = len(keypoints_2d)
        depths = np.full(N, np.nan, dtype=np.float32)

        H, W = depth_image.shape

        # 转换为整数坐标
        coords = np.round(keypoints_2d).astype(int)

        # 边界检查（向量化）
        valid_mask = (
            (coords[:, 0] >= 0) & (coords[:, 0] < W) &
            (coords[:, 1] >= 0) & (coords[:, 1] < H) &
            (scores > self.min_score_threshold)
        )

        # 只处理有效点
        valid_coords = coords[valid_mask]

        if len(valid_coords) > 0:
            # 批量提取深度（使用高级索引）
            depth_values = depth_image[valid_coords[:, 1], valid_coords[:, 0]]

            # 批量转换单位
            depth_m_values = depth_values * depth_scale

            # 范围检查
            range_valid = (depth_m_values >= self.depth_min) & (depth_m_values <= self.depth_max)

            # 赋值（只给有效的）
            depths[valid_mask] = np.where(range_valid, depth_m_values, np.nan)

        # 格式化文本（这一步仍需循环，但已经筛选过）
        depth_texts = []
        for d in depths:
            if np.isnan(d):
                depth_texts.append("")
            else:
                depth_texts.append(self._format_depth(d))

        return depths, depth_texts
