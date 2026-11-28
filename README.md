# a3u-pingpong-vision

乒乓球机器人视觉项目工作区。本仓库只承载视觉观测、标定、单帧定位和误差验证，不包含机器人控制代码。

## 当前范围

当前只做两件事：

1. 对一帧 RGB-D 图像估计乒乓球球心、像素协方差和候选三维位置。
2. 在 Mocap 球心身份、时间同步和相机外参均已验证时，逐帧比较视觉结果与 Mocap 参考。

不包含连续轨迹拟合、EKF、重力模型、反弹模型或轨迹预测。连续三维追踪必须在后续完成独立物理建模后另立模块。

实验方法和采集门槛见：

- [单帧定位误差实验方案](docs/single-frame-validation-experiment-plan.md)
- [动捕单帧验证采集清单](docs/mocap-capture-checklist.md)
- [单帧定位与动捕校验](docs/single-frame-localization.md)

## 单帧定位

```bash
python -m ball_tracking single-frame /path/to/d457_sequence \
  --camera-info robot_param/hal/d457_chest_front_depth_camera_info.yaml \
  --sequence 750 --u 644.9 --v 537.7 --roi-radius 50 \
  --output-directory /path/to/private-data/analysis/single-frame
```

输出包括：

- 球心 `(u, v)` 和 2×2 像素协方差；
- 95% 像素误差椭圆；
- 拖影长短轴与置信状态；
- 深度块中值、深度标准差和候选三维位置；
- 三维误差半径。该半径是误差传播估计，不是未经 Mocap 验证的真实精度。

检查 D457 目录：

```bash
python -m ball_tracking rgbd-inspect /path/to/d457_sequence \
  --camera-info robot_param/hal/d457_chest_front_depth_camera_info.yaml \
  --depth-scale-m 0.001 --assume-aligned-depth
```

## 单帧批量统计

先从检测有效帧按纯当前帧门限确定最终位置集：

```bash
python tools/filter_single_frame_positions.py \
  --measurements-csv /path/to/private-data/analysis/single_frame_measurements.csv \
  --accepted-events event-a,event-b \
  --output-csv /path/to/private-data/analysis/single_frame_positions.csv \
  --output-summary-json /path/to/private-data/analysis/single_frame_positions_summary.json
```

手册中的人工确认球段通过 `--accepted-events` 明确给出。面积、长短轴比、填充率、ROI 位移和独立 HSV 质心差均由命令行门限控制；不使用相邻帧或物理模型。

随后只做静态统计：

```bash
python tools/summarize_single_frame_positions.py \
  --positions-csv /path/to/private-data/analysis/single_frame_positions.csv \
  --measurements-csv /path/to/private-data/analysis/single_frame_measurements.csv \
  --output-directory /path/to/private-data/analysis/single-frame-summary
```

统计项包括主中心与独立 HSV 连通域质心的逐帧差、预测 95% 椭圆覆盖率和候选三维误差半径。该结果是图内一致性检查，不能代替 Mocap 绝对误差。

灰色单反光点球使用专用 Hough/低饱和灰色检测器。动捕投影只作为粗略 ROI，最终中心必须来自当前帧：

```bash
python tools/extract_mocap_seeded_single_frame_batch.py \
  --archive /path/to/private-recording.zip \
  --archive-prefix recording-name \
  --camera-info robot_param/hal/d457_chest_front_depth_camera_info.yaml \
  --mocap-csv /path/to/private-data/mocap/frames.csv \
  --pose-json /path/to/private-data/calibration/T_camera_mocap.json \
  --camera-epoch-wall-ns 1700000000000000000 \
  --time-offset-s 0.0 --start-s 0 --end-s 60 \
  --background /path/to/private-data/analysis/stable-background.npy \
  --output-csv /path/to/private-data/analysis/gray_positions.csv \
  --output-summary-json /path/to/private-data/analysis/gray_positions_summary.json
```

灰色球经 A3 Ultra URDF/Mocap 桌面轴修正后的实测结果表明：二维误差约为 `4.8/10.7 px` P50/P95，三维误差约为 `40.9/50.2 mm` P50/P95。现场原始数据和逐帧分析结果保留在本地私有工作区。

## 动捕误差校验

只有以下三项全部成立时才计算绝对误差：

1. Mocap 点已确认是球心，而不是球台、人体、球拍或其他反光点；
2. 相机时间与 Mocap 时间已通过专用同步实验确认；
3. 相机到 Mocap 世界系的外参已通过独立静态点验证。

命令：

```bash
python tools/evaluate_single_frame_mocap.py \
  --visual-csv /path/to/private-data/analysis/single_frame_positions.csv \
  --mocap-csv /path/to/private-data/mocap/ball_center.csv \
  --pose-json /path/to/private-data/calibration/T_camera_mocap.json \
  --camera-info robot_param/hal/d457_chest_front_depth_camera_info.yaml \
  --camera-first-source-stamp-ns 1700000000000000000 \
  --time-offset-s 0.0 \
  --mocap-role ball_center \
  --mocap-ball-identity-verified \
  --time-sync-verified \
  --extrinsics-verified \
  --output-directory /path/to/private-data/analysis/mocap-validation
```

任一验证标志缺失时，工具会拒绝配对并输出 `paired_frames=0`、阻断原因和空误差表。这是有意设计，避免用最近邻误配制造虚假精度。

逐帧目视核查投影：

```bash
python tools/render_mocap_projection_check.py \
  --archive /path/to/private-recording.zip \
  --archive-prefix recording-name \
  --camera-info robot_param/hal/d457_chest_front_depth_camera_info.yaml \
  --pose-json /path/to/private-data/calibration/T_camera_mocap.json \
  --mocap-csv /path/to/private-data/mocap/ball_center.csv \
  --mocap-start-s 12.0 --mocap-end-s 12.4 \
  --offsets-s=-0.10,0.0,0.10 --samples 8 \
  --crop-half-size 80 --crop-scale 3 \
  --output /path/to/private-data/analysis/projection-check.png
```

## 数据安全

- 原始图像、视频、Mocap 和标定数据只放 `vision/private-data/`；
- 不把 `private-data` 复制到本仓库；
- 不提交包含现场影像、机器人凭据或未脱敏动捕数据的文件；
- 代码、schema 和不含私有数据的验证结果可以进入 Git。

## 面部相机球台定位

历史的面部相机测距工具仍保留在仓库中，运行说明见 [面部相机球台定位运行指南](docs/face-table-test-runbook.md)。
