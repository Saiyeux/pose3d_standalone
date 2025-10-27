#!/usr/bin/env python3
"""
RealSense L515 实时3D人体姿态估计
=================================

结合RGB-D流和3D姿态估计，实时显示骨架和关键点深度值。

特性:
- 健壮的L515数据采集（永不因超时退出）
- 实时深度值标注
- 性能监控和优化
- 用户交互控制
"""

import os
import sys
import time
import logging
from datetime import datetime
from argparse import ArgumentParser
from collections import deque
from typing import List

import cv2
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 重要：先导入 mmdet，确保其组件注册到正确的注册表
try:
    import mmdet  # noqa: F401
    from mmdet.apis import inference_detector, init_detector
    # 导入 mmdet 的数据流水线组件以确保注册
    import mmdet.datasets  # noqa: F401
    import mmdet.datasets.transforms  # noqa: F401
    has_mmdet = True
except (ImportError, ModuleNotFoundError):
    has_mmdet = False

from mmpose.apis import inference_topdown, init_model
from mmpose.utils import adapt_mmdet_pipeline
from rtmpose3d import *  # noqa: F401, F403
from realsense_utils import RealSenseL515Capture, RealtimeDepthQuery, SingleViewVisualizer


class FPSCounter:
    """FPS计数器，使用移动平均"""
    def __init__(self, window_size=30):
        self.timestamps = deque(maxlen=window_size)

    def update(self):
        self.timestamps.append(time.time())

    def get_fps(self):
        if len(self.timestamps) < 2:
            return 0.0
        time_diff = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / time_diff if time_diff > 0 else 0.0


def parse_args():
    parser = ArgumentParser(description='RealSense L515 实时3D姿态估计')

    # 模型参数
    parser.add_argument('det_config', help='检测器配置文件')
    parser.add_argument('det_checkpoint', help='检测器权重文件')
    parser.add_argument('pose3d_estimator_config', help='3D姿态估计器配置文件')
    parser.add_argument('pose3d_estimator_checkpoint', help='3D姿态估计器权重文件')

    # 设备参数
    parser.add_argument('--device', default='cpu', help='推理设备 (cpu/cuda:0)')

    # L515参数
    parser.add_argument('--rgb-resolution', default='1280x720',
                       help='RGB分辨率 (格式: WIDTHxHEIGHT)')
    parser.add_argument('--depth-resolution', default='1024x768',
                       help='深度分辨率 (格式: WIDTHxHEIGHT)')
    parser.add_argument('--fps', type=int, default=30, help='帧率')
    parser.add_argument('--laser-power', type=int, default=100,
                       help='L515激光功率 (0-100)')

    # 检测和姿态参数
    parser.add_argument('--bbox-thr', type=float, default=0.5,
                       help='检测框置信度阈值')
    parser.add_argument('--kpt-thr', type=float, default=0.3,
                       help='关键点置信度阈值')

    # 性能优化参数
    parser.add_argument('--skip-frames', type=int, default=0,
                       help='跳帧处理 (0=处理所有帧, 1=每2帧处理1帧)')
    parser.add_argument('--resize-factor', type=float, default=1.0,
                       help='输入图像缩放因子')
    parser.add_argument('--max-persons', type=int, default=1,
                       help='最大处理人数 (-1=全部)')

    # 可视化参数
    parser.add_argument('--thickness', type=int, default=2,
                       help='骨架线条粗细')
    parser.add_argument('--radius', type=int, default=4,
                       help='关键点半径')
    parser.add_argument('--show-fps', action='store_true',
                       help='显示FPS信息')

    # 输出参数
    parser.add_argument('--output-root', type=str, default='output/realsense_l515',
                       help='输出目录')
    parser.add_argument('--save-video', action='store_true',
                       help='保存视频')

    return parser.parse_args()


def setup_logging(output_root):
    """设置日志系统，同时输出到文件和终端"""
    # 创建日志目录
    log_dir = os.path.join(output_root, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # 生成日志文件名（带时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"pose3d_log_{timestamp}.txt")

    # 配置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    return log_file


def log_print(message):
    """同时输出到日志和终端的打印函数"""
    logging.info(message)


def main():
    # ========== 1. 初始化阶段 ==========
    args = parse_args()

    # 设置日志
    log_file = setup_logging(args.output_root)

    log_print("\n" + "="*60)
    log_print("  RealSense L515 实时3D人体姿态估计")
    log_print("="*60)
    log_print(f"日志文件: {log_file}\n")

    # 解析分辨率
    rgb_w, rgb_h = map(int, args.rgb_resolution.split('x'))
    depth_w, depth_h = map(int, args.depth_resolution.split('x'))

    # 1.1 初始化L515
    log_print("1. 初始化RealSense L515...")
    l515 = RealSenseL515Capture(
        rgb_resolution=(rgb_w, rgb_h),
        depth_resolution=(depth_w, depth_h),
        fps=args.fps,
        laser_power=args.laser_power
    )

    if not l515.initialize(max_retries=5, retry_delay=2.0):
        log_print("\n✗ 无法初始化L515，程序退出")
        return

    # 1.2 初始化检测器
    if not has_mmdet:
        log_print("\n✗ 未安装mmdet，无法进行人体检测")
        l515.release()
        return

    log_print("\n2. 加载检测模型...")
    detector = init_detector(
        args.det_config,
        args.det_checkpoint,
        device=args.device
    )
    # 适配 mmdet 流水线以兼容 mmpose
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)
    log_print("   ✓ 检测器加载完成")

    # 1.3 初始化姿态估计器
    log_print("\n3. 加载3D姿态估计模型...")
    pose_estimator = init_model(
        args.pose3d_estimator_config,
        args.pose3d_estimator_checkpoint,
        device=args.device
    )
    log_print("   ✓ 姿态估计器加载完成")

    # 1.4 初始化深度查询
    depth_query = RealtimeDepthQuery(
        min_score_threshold=args.kpt_thr
    )

    # 1.5 初始化可视化
    visualizer = SingleViewVisualizer(
        skeleton_thickness=args.thickness,
        keypoint_radius=args.radius,
        kpt_thr=args.kpt_thr
    )

    # 1.6 初始化其他组件
    fps_counter = FPSCounter(window_size=30)

    # 创建输出目录
    if args.save_video:
        os.makedirs(args.output_root, exist_ok=True)
        video_writer = None
        video_path = os.path.join(args.output_root,
                                  f"l515_pose_{int(time.time())}.mp4")
    else:
        video_writer = None

    # ========== 2. 主循环 ==========
    frame_count = 0
    valid_frame_count = 0
    paused = False
    recording = args.save_video
    show_all_keypoints = False

    log_print("\n" + "="*60)
    log_print("开始实时处理")
    log_print("="*60)
    log_print("\n控制说明:")
    log_print("  SPACE - 暂停/继续")
    log_print("  K     - 切换关键点显示模式 (17点/133点)")
    log_print("  +/-   - 增加/减少关键点置信度阈值")
    log_print("  S     - 打印统计信息")
    log_print("  D     - 保存调试图像")
    log_print("  ESC   - 退出")
    log_print("="*60 + "\n")

    last_status_print = time.time()
    status_print_interval = 10.0  # 每10秒打印一次状态

    try:
        while True:
            # 2.1 获取帧（关键：永远不因超时退出）
            rgb_frame, depth_frame, timestamp = l515.get_aligned_frames(
                timeout_ms=2000,
                retry_on_timeout=True
            )

            # 2.2 帧无效处理
            if rgb_frame is None or depth_frame is None:
                # 无效帧，但不退出！显示等待画面
                if frame_count == 0:
                    waiting_frame = np.zeros((rgb_h, rgb_w, 3), dtype=np.uint8)
                    cv2.putText(
                        waiting_frame,
                        "Waiting for camera frames...",
                        (rgb_w//2 - 200, rgb_h//2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 255),
                        2
                    )
                    cv2.imshow('RealSense L515 - 3D Pose + Depth', waiting_frame)

                key = cv2.waitKey(10) & 0xFF
                if key == 27:  # ESC
                    log_print("\n用户请求退出")
                    break
                elif key == ord('s') or key == ord('S'):
                    print_stats(l515, fps_counter, valid_frame_count, frame_count)

                frame_count += 1
                continue

            # 2.3 成功获取帧
            valid_frame_count += 1

            if valid_frame_count == 1:
                log_print("✓ 开始接收帧流\n")

            # 2.4 暂停控制
            if paused:
                cv2.putText(rgb_frame, "PAUSED", (50, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 3)
                cv2.imshow('RealSense L515 - 3D Pose + Depth', rgb_frame)

                key = cv2.waitKey(10) & 0xFF
                if key == ord(' '):
                    paused = False
                    log_print("继续处理")
                elif key == 27:
                    break
                elif key == ord('s') or key == ord('S'):
                    print_stats(l515, fps_counter, valid_frame_count, frame_count)

                continue

            # 2.5 帧跳过（性能优化）
            if args.skip_frames > 0 and valid_frame_count % (args.skip_frames + 1) != 0:
                frame_count += 1
                continue

            # 2.6 调整分辨率
            if args.resize_factor < 1.0:
                rgb_resized = cv2.resize(
                    rgb_frame, None,
                    fx=args.resize_factor,
                    fy=args.resize_factor
                )
            else:
                rgb_resized = rgb_frame

            # 2.7 人体检测
            try:
                det_result = inference_detector(detector, rgb_resized)
                pred_instance = det_result.pred_instances.cpu().numpy()
                bboxes = pred_instance.bboxes
                scores = pred_instance.scores

                # 调试信息：打印检测到的所有框和分数
                if frame_count % 30 == 0 and len(scores) > 0:
                    log_print(f"\n[DEBUG] 检测到 {len(scores)} 个框:")
                    for i, score in enumerate(scores[:5]):  # 只打印前5个
                        print(f"  框{i}: 置信度={score:.3f}, bbox={bboxes[i]}")
                    log_print(f"  当前阈值: {args.bbox_thr}")
                elif frame_count % 30 == 0:
                    log_print(f"\n[DEBUG] 未检测到任何框")

                # 过滤低置信度
                valid_idx = scores > args.bbox_thr
                bboxes = bboxes[valid_idx]

            except Exception as e:
                log_print(f"检测失败: {e}")
                bboxes = np.array([])

            # 2.8 无人检测到
            if len(bboxes) == 0:
                vis_frame = rgb_frame.copy()
                cv2.putText(vis_frame, "No person detected", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

                fps_counter.update()
                if args.show_fps:
                    visualizer.add_performance_overlay(
                        vis_frame, fps_counter.get_fps(),
                        valid_frame_count, 0, recording
                    )

                cv2.imshow('RealSense L515 - 3D Pose + Depth', vis_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                elif key == ord('s') or key == ord('S'):
                    print_stats(l515, fps_counter, valid_frame_count, frame_count)
                elif key == ord('d') or key == ord('D'):
                    debug_path = os.path.join(args.output_root, f"debug_frame_{frame_count}.jpg")
                    os.makedirs(args.output_root, exist_ok=True)
                    cv2.imwrite(debug_path, rgb_resized)
                    log_print(f"\n保存调试图像: {debug_path}")

                # 写入视频（如果录制）
                if recording and video_writer is not None:
                    video_writer.write(vis_frame)

                frame_count += 1
                continue

            # 2.9 限制人数
            if args.max_persons > 0:
                bboxes = bboxes[:args.max_persons]

            if frame_count % 60 == 0:
                log_print(f"[过滤后] 准备进行姿态估计的框数: {len(bboxes)}")

            # 2.10 3D姿态估计
            try:
                pose_results = inference_topdown(pose_estimator, rgb_resized, bboxes)
                if frame_count % 60 == 0:
                    log_print(f"\n[姿态估计] 输入框数: {len(bboxes)}, 输出结果数: {len(pose_results)}")
            except Exception as e:
                log_print(f"姿态估计失败: {e}")
                pose_results = []

            # 2.11 深度查询和属性准备
            all_depth_texts = []
            processed_poses = []

            if frame_count % 60 == 0:
                log_print(f"[处理前] pose_results数量: {len(pose_results)}")

            for pose_idx, pose_result in enumerate(pose_results):
                pred_instances = pose_result.pred_instances

                try:
                    # mmpose 输出格式：keypoints 形状为 (num_instances, num_keypoints, 2)
                    # keypoint_scores 形状为 (num_instances, num_keypoints)
                    # 我们逐个处理每个instance
                    num_instances = len(pred_instances)

                    if frame_count % 60 == 0:
                        log_print(f"  pose_result[{pose_idx}]: num_instances={num_instances}")

                    for inst_idx in range(num_instances):
                        # 提取单个instance的数据
                        # keypoints: 3D世界坐标 (133, 3)
                        keypoints_3d = pred_instances.keypoints[inst_idx]
                        scores_kpt = pred_instances.keypoint_scores[inst_idx]  # (133,)

                        # transformed_keypoints: 2D投影坐标 (133, 2) - 用于绘制和深度查询
                        keypoints_2d = pred_instances.transformed_keypoints[inst_idx]

                        # 深度查询
                        depths, depth_texts = depth_query.query_keypoint_depths(
                            keypoints_2d=keypoints_2d,
                            depth_image=depth_frame,
                            scores=scores_kpt,
                            depth_scale=l515.depth_scale
                        )

                        # 调试信息：每60帧打印一次关键点统计
                        if frame_count % 60 == 0:
                            valid_kpts = np.sum(scores_kpt > args.kpt_thr)
                            log_print(f"\n[关键点调试] Instance {inst_idx}:")
                            log_print(f"  总关键点数: {len(scores_kpt)}")
                            log_print(f"  置信度>{args.kpt_thr}的点: {valid_kpts}")
                            log_print(f"  关键点置信度范围: [{scores_kpt.min():.3f}, {scores_kpt.max():.3f}]")
                            log_print(f"  前5个关键点置信度: {scores_kpt[:5]}")
                            log_print(f"  前5个2D坐标(像素): {keypoints_2d[:5]}")
                            log_print(f"  前5个3D坐标(米): {keypoints_3d[:5]}")
                            log_print(f"  图像尺寸: {rgb_frame.shape[:2]}")
                            log_print(f"  有效深度数: {np.sum(~np.isnan(depths))}")
                            log_print(f"  平均深度: {np.nanmean(depths):.2f}m")
                            log_print(f"  当前可视化器阈值: {visualizer.kpt_thr}")

                        # 创建简化的pose对象用于可视化
                        class SimplePose:
                            pass

                        simple_pose = SimplePose()
                        simple_pose.keypoints_2d = keypoints_2d
                        simple_pose.scores = scores_kpt
                        simple_pose.keypoints_depth = depths
                        simple_pose.avg_depth = np.nanmean(depths)

                        # 如果有bbox信息，也添加
                        if hasattr(pred_instances, 'bboxes') and len(pred_instances.bboxes) > inst_idx:
                            simple_pose.bbox = pred_instances.bboxes[inst_idx]

                        processed_poses.append(simple_pose)
                        all_depth_texts.append(depth_texts)

                except Exception as e:
                    log_print(f"未预期的错误: {e}")
                    import traceback
                    traceback.print_exc()

            if frame_count % 60 == 0:
                log_print(f"[处理后] processed_poses数量: {len(processed_poses)}")

            # 2.12 可视化
            try:
                if frame_count % 60 == 0:
                    log_print(f"\n[可视化调试] poses数量: {len(processed_poses)}, 阈值: {visualizer.kpt_thr}")
                    for idx, pose in enumerate(processed_poses):
                        valid_for_vis = np.sum(pose.scores > visualizer.kpt_thr)
                        log_print(f"  人{idx}: 有效关键点数={valid_for_vis}")

                vis_frame = visualizer.render_pose_with_depth(
                    rgb_frame=rgb_frame,
                    poses=processed_poses,
                    depth_texts=all_depth_texts,
                    show_all_keypoints=show_all_keypoints,
                    debug=(frame_count % 60 == 0)  # 每60帧启用调试
                )
            except Exception as e:
                log_print(f"可视化失败: {e}")
                import traceback
                traceback.print_exc()
                vis_frame = rgb_frame.copy()

            # 2.13 添加性能信息和调试文本
            fps_counter.update()
            if args.show_fps:
                visualizer.add_performance_overlay(
                    vis_frame,
                    fps_counter.get_fps(),
                    valid_frame_count,
                    len(processed_poses),
                    recording
                )

            # 始终在屏幕上显示当前阈值（帮助调试）
            if len(processed_poses) > 0:
                pose = processed_poses[0]
                valid_kpts = np.sum(pose.scores > visualizer.kpt_thr)
                debug_text = f"Thr: {visualizer.kpt_thr:.2f} | Valid Kpts: {valid_kpts}/133 | Press -/+ to adjust"
                cv2.putText(vis_frame, debug_text, (10, vis_frame.shape[0] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            else:
                debug_text = f"Thr: {visualizer.kpt_thr:.2f} | No pose detected"
                cv2.putText(vis_frame, debug_text, (10, vis_frame.shape[0] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # 2.14 显示
            cv2.imshow('RealSense L515 - 3D Pose + Depth', vis_frame)

            # 2.15 录制
            if recording:
                if video_writer is None:
                    # 初始化video writer
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    video_writer = cv2.VideoWriter(
                        video_path, fourcc, args.fps,
                        (vis_frame.shape[1], vis_frame.shape[0])
                    )
                    log_print(f"开始录制: {video_path}")

                video_writer.write(vis_frame)

            # 2.16 用户交互
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                log_print("\n用户请求退出")
                break
            elif key == ord(' '):  # SPACE
                paused = True
                log_print("暂停 (按SPACE继续)")
            elif key == ord('k') or key == ord('K'):
                show_all_keypoints = not show_all_keypoints
                mode = "所有133个关键点" if show_all_keypoints else "主要17个关键点"
                log_print(f"切换显示: {mode}")
            elif key == ord('+') or key == ord('='):
                visualizer.kpt_thr = min(1.0, visualizer.kpt_thr + 0.05)
                log_print(f"关键点阈值增加到: {visualizer.kpt_thr:.2f}")
            elif key == ord('-') or key == ord('_'):
                visualizer.kpt_thr = max(0.0, visualizer.kpt_thr - 0.05)
                log_print(f"关键点阈值降低到: {visualizer.kpt_thr:.2f}")
            elif key == ord('s') or key == ord('S'):
                print_stats(l515, fps_counter, valid_frame_count, frame_count)

            # 2.17 定期打印状态
            current_time = time.time()
            if current_time - last_status_print > status_print_interval:
                print_brief_status(l515, fps_counter, valid_frame_count, frame_count)
                last_status_print = current_time

            frame_count += 1

    except KeyboardInterrupt:
        log_print("\n\n收到中断信号 (Ctrl+C)")

    except Exception as e:
        log_print(f"\n\n未预期的错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # ========== 3. 清理阶段 ==========
        log_print("\n" + "="*60)
        log_print("清理资源...")
        log_print("="*60)

        if video_writer is not None:
            video_writer.release()
            log_print(f"✓ 视频已保存: {video_path}")

        l515.release()
        cv2.destroyAllWindows()

        # 打印最终统计
        log_print("\n" + "="*60)
        log_print("运行统计")
        log_print("="*60)
        log_print(f"总循环次数: {frame_count}")
        log_print(f"有效帧数: {valid_frame_count}")
        log_print(f"无效帧数: {frame_count - valid_frame_count}")
        if frame_count > 0:
            log_print(f"有效率: {valid_frame_count/frame_count*100:.1f}%")
        log_print(f"平均FPS: {fps_counter.get_fps():.2f}")

        stats = l515.get_stats()
        log_print(f"\nRealSense健康状态: {'✓ 良好' if stats['is_healthy'] else '✗ 异常'}")
        log_print(f"总超时次数: {stats['total_timeout_count']}")

        log_print("="*60)
        log_print(f"\n📄 完整日志已保存至: {log_file}")
        log_print("程序正常退出")


def print_stats(l515, fps_counter, valid_frames, total_frames):
    """打印详细统计"""
    log_print("\n" + "="*60)
    log_print("实时统计")
    log_print("="*60)

    stats = l515.get_stats()

    valid_rate = valid_frames / total_frames * 100 if total_frames > 0 else 0
    log_print(f"处理帧数: {valid_frames} / {total_frames} (有效率: {valid_rate:.1f}%)")
    log_print(f"当前FPS: {fps_counter.get_fps():.2f}")

    if 'avg_fps' in stats:
        log_print(f"相机FPS: {stats['avg_fps']:.2f}")
        log_print(f"帧间隔: {stats['avg_interval_ms']:.1f}ms")

    log_print(f"超时次数: {stats['total_timeout_count']}")
    log_print(f"连续失败: {stats['consecutive_failures']}")
    log_print(f"健康状态: {'✓ 良好' if stats['is_healthy'] else '✗ 异常'}")
    log_print("="*60 + "\n")


def print_brief_status(l515, fps_counter, valid_frames, total_frames):
    """简要状态（定期打印）"""
    stats = l515.get_stats()
    valid_rate = valid_frames / total_frames * 100 if total_frames > 0 else 0

    log_print(f"[状态] 帧: {valid_frames}/{total_frames} ({valid_rate:.1f}%) | "
          f"FPS: {fps_counter.get_fps():.1f} | "
          f"超时: {stats['total_timeout_count']} | "
          f"连续失败: {stats['consecutive_failures']}")


if __name__ == '__main__':
    main()
