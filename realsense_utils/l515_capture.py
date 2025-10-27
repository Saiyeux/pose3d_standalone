"""
RealSense L515 数据采集模块

提供健壮的L515相机初始化和帧获取功能，具有自动重试和超时处理能力。
"""

import pyrealsense2 as rs
import numpy as np
import time
from typing import Optional, Tuple


class RealSenseL515Capture:
    """
    RealSense L515数据采集（健壮版）

    特性:
    - 自动重试机制
    - 超时容错
    - 连续失败保护
    - 详细日志
    """

    def __init__(
        self,
        rgb_resolution=(1280, 720),
        depth_resolution=(1024, 768),
        fps=30,
        laser_power=100,
        confidence_threshold=1
    ):
        """
        初始化L515采集器

        Args:
            rgb_resolution: RGB流分辨率 (width, height)
            depth_resolution: 深度流分辨率 (width, height)
            fps: 帧率
            laser_power: 激光功率 0-100%
            confidence_threshold: 置信度阈值 0-3
        """
        self.rgb_resolution = rgb_resolution
        self.depth_resolution = depth_resolution
        self.fps = fps
        self.laser_power = laser_power
        self.confidence_threshold = confidence_threshold

        # Pipeline对象
        self.pipeline = None
        self.align = None
        self.profile = None

        # 相机参数
        self.K_matrix = None
        self.depth_scale = None

        # 状态跟踪
        self.is_initialized = False
        self.consecutive_failures = 0
        self.max_consecutive_failures = 30  # 连续失败30次后警告
        self.total_timeout_count = 0

        # 性能统计
        self.last_frame_time = None
        self.frame_interval_avg = None


    def initialize(self, max_retries=5, retry_delay=2.0) -> bool:
        """
        初始化L515相机（带重试）

        Args:
            max_retries: 最大重试次数
            retry_delay: 重试间隔（秒）

        Returns:
            成功返回True，失败返回False
        """
        print("初始化RealSense L515...")

        for attempt in range(max_retries):
            try:
                # 1. 检测设备
                print(f"尝试 {attempt + 1}/{max_retries}: 检测L515设备...")
                ctx = rs.context()
                devices = ctx.query_devices()

                if len(devices) == 0:
                    print(f"  未检测到RealSense设备，{retry_delay}秒后重试...")
                    time.sleep(retry_delay)
                    continue

                device = devices[0]
                device_name = device.get_info(rs.camera_info.name)
                serial_number = device.get_info(rs.camera_info.serial_number)

                print(f"  检测到设备: {device_name} (SN: {serial_number})")

                # 检查是否是L515
                product_line = device.get_info(rs.camera_info.product_line)
                if "L500" not in product_line:
                    print(f"  警告: 设备不是L515，而是 {device_name}")
                    print(f"  程序将继续运行，但可能需要调整参数")

                # 2. 配置pipeline
                self.pipeline = rs.pipeline()
                config = rs.config()

                # 启用流
                config.enable_stream(
                    rs.stream.depth,
                    self.depth_resolution[0],
                    self.depth_resolution[1],
                    rs.format.z16,
                    self.fps
                )
                config.enable_stream(
                    rs.stream.color,
                    self.rgb_resolution[0],
                    self.rgb_resolution[1],
                    rs.format.bgr8,
                    self.fps
                )

                # 3. 启动pipeline
                print("  启动pipeline...")
                self.profile = self.pipeline.start(config)

                # 4. 配置深度传感器
                depth_sensor = self.profile.get_device().first_depth_sensor()
                self.depth_scale = depth_sensor.get_depth_scale()

                print(f"  深度缩放因子: {self.depth_scale}")

                # L515特有配置
                if depth_sensor.supports(rs.option.laser_power):
                    depth_sensor.set_option(rs.option.laser_power, self.laser_power)
                    print(f"  激光功率: {self.laser_power}%")

                if depth_sensor.supports(rs.option.confidence_threshold):
                    depth_sensor.set_option(rs.option.confidence_threshold, self.confidence_threshold)
                    print(f"  置信度阈值: {self.confidence_threshold}")

                # 5. 配置对齐
                self.align = rs.align(rs.stream.color)

                # 6. 获取相机内参
                color_stream = self.profile.get_stream(rs.stream.color)
                color_profile = color_stream.as_video_stream_profile()
                intrinsics = color_profile.get_intrinsics()

                self.K_matrix = np.array([
                    [intrinsics.fx, 0, intrinsics.ppx],
                    [0, intrinsics.fy, intrinsics.ppy],
                    [0, 0, 1]
                ])

                print(f"  相机内参矩阵:\n{self.K_matrix}")

                # 7. 预热：丢弃前几帧（重要！）
                print("  相机预热中...")
                self._warmup(warmup_frames=30, timeout_ms=5000)

                self.is_initialized = True
                print("✓ L515初始化成功！\n")
                return True

            except RuntimeError as e:
                print(f"  初始化失败: {e}")
                if "No device connected" in str(e):
                    print(f"  请检查USB连接，{retry_delay}秒后重试...")
                elif "Couldn't resolve" in str(e):
                    print(f"  配置错误，{retry_delay}秒后重试...")
                else:
                    print(f"  运行时错误，{retry_delay}秒后重试...")

                # 清理
                if self.pipeline:
                    try:
                        self.pipeline.stop()
                    except:
                        pass
                    self.pipeline = None

                time.sleep(retry_delay)

            except Exception as e:
                print(f"  未知错误: {e}")
                time.sleep(retry_delay)

        print("✗ L515初始化失败，已达到最大重试次数")
        return False


    def _warmup(self, warmup_frames=30, timeout_ms=5000):
        """
        相机预热：丢弃前几帧

        初始化后前几帧可能不稳定，需要丢弃
        """
        successful_frames = 0
        max_attempts = warmup_frames * 3  # 最多尝试3倍帧数
        attempt = 0

        while successful_frames < warmup_frames and attempt < max_attempts:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=timeout_ms)
                if frames:
                    successful_frames += 1
                    if successful_frames % 10 == 0:
                        print(f"    预热进度: {successful_frames}/{warmup_frames}")
            except RuntimeError:
                # 超时，继续尝试
                pass

            attempt += 1

        if successful_frames < warmup_frames:
            print(f"  警告: 预热未完成 ({successful_frames}/{warmup_frames} 帧)")
        else:
            print(f"  预热完成 ({successful_frames} 帧)")


    def get_aligned_frames(
        self,
        timeout_ms=2000,  # 默认2秒超时（不要用5秒）
        retry_on_timeout=True
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
        """
        获取对齐的RGB和深度帧（健壮版）

        Args:
            timeout_ms: 超时时间（毫秒）
            retry_on_timeout: 超时后是否重试

        Returns:
            (rgb_frame, depth_frame, timestamp) 或 (None, None, None)
        """
        if not self.is_initialized:
            print("错误: L515未初始化")
            return None, None, None

        max_retries = 3 if retry_on_timeout else 1

        for retry in range(max_retries):
            try:
                # 1. 等待帧（关键：使用较短超时）
                frames = self.pipeline.wait_for_frames(timeout_ms=timeout_ms)

                if not frames:
                    if retry < max_retries - 1:
                        continue
                    else:
                        self._handle_timeout()
                        return None, None, None

                # 2. 对齐深度到RGB
                aligned_frames = self.align.process(frames)

                # 3. 提取帧
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()

                # 4. 验证帧有效性
                if not depth_frame or not color_frame:
                    if retry < max_retries - 1:
                        continue
                    else:
                        self._handle_invalid_frame()
                        return None, None, None

                # 5. 转换为numpy数组
                depth_image = np.asanyarray(depth_frame.get_data())
                color_image = np.asanyarray(color_frame.get_data())

                # 6. 获取时间戳
                timestamp = frames.get_timestamp() / 1000.0  # 转换为秒

                # 7. 成功，重置失败计数
                self.consecutive_failures = 0

                # 8. 更新性能统计
                self._update_stats(timestamp)

                return color_image, depth_image, timestamp

            except RuntimeError as e:
                if "Couldn't deliver frame" in str(e) or "timeout" in str(e).lower():
                    # 超时或无法传输帧
                    if retry < max_retries - 1:
                        # 还有重试机会，短暂等待后继续
                        time.sleep(0.05)  # 50ms
                        continue
                    else:
                        # 已达最大重试次数
                        self._handle_timeout()
                        return None, None, None
                else:
                    # 其他运行时错误
                    print(f"RuntimeError: {e}")
                    self._handle_error(str(e))
                    return None, None, None

            except Exception as e:
                # 未知错误
                print(f"未知错误: {e}")
                self._handle_error(str(e))
                return None, None, None

        # 理论上不应该到这里
        return None, None, None


    def _handle_timeout(self):
        """处理超时"""
        self.consecutive_failures += 1
        self.total_timeout_count += 1

        # 只在关键节点打印（避免刷屏）
        if self.consecutive_failures == 1:
            print("⚠ 帧获取超时（这是正常的，继续运行...）")
        elif self.consecutive_failures == 10:
            print(f"⚠ 连续超时 {self.consecutive_failures} 次")
        elif self.consecutive_failures >= self.max_consecutive_failures:
            print(f"⚠⚠ 警告：连续失败 {self.consecutive_failures} 次！")
            print("   可能原因：")
            print("   1. USB线缆松动或质量差")
            print("   2. USB端口供电不足")
            print("   3. 相机硬件故障")
            print("   程序将继续尝试...")


    def _handle_invalid_frame(self):
        """处理无效帧"""
        self.consecutive_failures += 1
        if self.consecutive_failures % 10 == 1:
            print(f"⚠ 获取到的帧无效 (连续失败: {self.consecutive_failures})")


    def _handle_error(self, error_msg: str):
        """处理其他错误"""
        self.consecutive_failures += 1
        if self.consecutive_failures % 10 == 1:
            print(f"⚠ 错误: {error_msg}")


    def _update_stats(self, timestamp: float):
        """更新性能统计"""
        if self.last_frame_time is not None:
            interval = timestamp - self.last_frame_time
            if self.frame_interval_avg is None:
                self.frame_interval_avg = interval
            else:
                # 指数移动平均
                self.frame_interval_avg = 0.9 * self.frame_interval_avg + 0.1 * interval

        self.last_frame_time = timestamp


    def get_stats(self) -> dict:
        """获取统计信息"""
        stats = {
            'total_timeout_count': self.total_timeout_count,
            'consecutive_failures': self.consecutive_failures,
            'is_healthy': self.consecutive_failures < 5,
        }

        if self.frame_interval_avg is not None:
            stats['avg_fps'] = 1.0 / self.frame_interval_avg if self.frame_interval_avg > 0 else 0
            stats['avg_interval_ms'] = self.frame_interval_avg * 1000

        return stats


    def release(self):
        """释放资源"""
        print("\n正在释放RealSense资源...")

        if self.pipeline:
            try:
                self.pipeline.stop()
                print("✓ Pipeline已停止")
            except Exception as e:
                print(f"停止pipeline时出错: {e}")

        # 打印统计信息
        if self.is_initialized:
            stats = self.get_stats()
            print(f"\n=== RealSense统计 ===")
            print(f"总超时次数: {stats['total_timeout_count']}")
            if 'avg_fps' in stats:
                print(f"平均FPS: {stats['avg_fps']:.2f}")
            print(f"健康状态: {'良好' if stats['is_healthy'] else '异常'}")

        self.is_initialized = False
        print("✓ 资源已释放")
