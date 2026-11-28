# 动捕单帧验证现场采集清单

本清单对应 `single-frame-validation-experiment-plan.md` 的动捕优先路线。目标是带回一组可以离线完成二维、三维、方向和拖影长度误差分析的数据。

## 1. 采集前固定项

- 固定相机、球桌和动捕坐标系，采集过程中不要移动。
- 关闭自动曝光和自动增益；记录曝光、增益和帧率。
- 保持机器人头部/腰部姿态固定；若必须运动，同步记录关节状态。
- 确认 D457 RGB、Depth、Mocap 均持续录制，无丢帧。
- 确认 FZMotion `Marker` 的编号、半径和坐标轴配置。
- 确认 Mocap 发的是 Z-up 还是 Y-up，并记录转换参数。
- 清空或遮挡容易误识别为乒乓球的反光物体。
- 检查磁盘空间。当前 D457 原始 RGB-D 约 16.6 GB / 120 s。

## 2. 相机内参

采集 20–30 张棋盘格图像：

- 覆盖画面中心与四角。
- 包含不同距离和倾斜角度。
- 图像清晰，不使用运动模糊帧。
- 保存原始图像、相机信息和采集配置。

输出：

```text
calibration/intrinsics.yaml
calibration/calibration_images/
```

## 3. 相机—动捕外参

将同一颗反光球依次放到 25–40 个静止位置：

- 覆盖画面中心、左、右、上、下。
- 至少包含近、中、远三个深度层。
- 每个位置保持 1 s 左右。
- 每个位置都必须同时被相机和 Mocap 看到。
- 记录位置编号，便于离线匹配。

建议布局：

| 深度带 | 位置数 |
|---|---:|
| 近景 | 8–10 |
| 中景 | 10–15 |
| 远景 | 7–15 |

输出：

```text
calibration/calibration_points.csv
calibration/T_camera_mocap.yaml
calibration/validation_points.csv
```

现场抽查：

- 将球移到外参采集未使用的位置。
- 相机检测球心投影与 Mocap 投影应基本重合。
- 若存在明显固定偏移，不要继续大量击球，先检查坐标轴、单位和外参。

## 4. 时间同步

首选：

- 相机和 Mocap 共用硬件触发或同一硬件时间基准。

没有硬件同步时：

1. 开始采集后，在共同视野内轻轻抛球或摆动固定在短杆上的球 1–2 s。
2. 速度约 1.5–4 m/s，覆盖水平和垂直方向。
3. 正常打若干个球。
4. 结束前再做一次相同同步运动。
5. 不要只记录静止球，静止数据无法约束时间偏移。

同步段至少满足：

- 相机中连续看到球不少于 20 帧。
- Mocap 中连续可见且无 `sequence` 缺口。
- 球速度足够大，时间平移会明显改变投影位置。

输出：

```text
sync/sync_start.csv
sync/sync_end.csv
sync/time_sync.json
```

## 5. Mocap 与静止球检查

选 5 个静止位置，每个录 5–10 s：

- 画面中心。
- 画面四角附近。
- 不同距离。

分析：

- Mocap 静态抖动。
- 相机中心重复性。
- 深度空洞率。
- 三维重复性。
- 预测误差椭圆覆盖率。

## 6. 击球采集

第一轮建议打 10–15 个成功球，不追求一次很多：

- 左、右、上、下四个运动象限都尽量有。
- 近、中、远三个距离都尽量有。
- 至少包含一个慢球、一个中速球和一个重拖影球。
- 每个球次前后各多保留至少 1 s。
- 球明显出画、Mocap 丢点或相机完全看不到时，将该球次标记为失败，不要删除原始数据。

若可以调整曝光：

- 固定一组正常曝光。
- 再采一组较短曝光。
- 再采一组较长曝光。
- 每组至少 5 个成功球次。

每个球次记录：

```text
trial_id,ball_type,exposure_us,gain,distance_band,direction_quadrant,hit_time_ns,status,notes
```

## 7. 必须带回的文件

```text
session_manifest.yaml
camera/manifest.jsonl
camera/rgb/
camera/depth/
mocap/source.mcap
mocap/frames.csv
calibration/intrinsics.yaml
calibration/T_camera_mocap.yaml
calibration/calibration_points.csv
calibration/validation_points.csv
sync/sync_start.csv
sync/sync_end.csv
sync/time_sync.json
trials.csv
```

每个文件保留原始采集时间、设备编号和参数版本。原始数据和派生结果只放在 `vision/private-data/`，严禁上传 GitHub。

## 8. 最低可用标准

满足以下条件即可开始第一阶段分析：

- 至少 5 个球次同时有相机球观测和 Mocap 连续轨迹。
- 外参留出点重投影 P95 小于 2 px。
- 同步偏移有明确最优值，原型不确定性小于 5 ms。
- Mocap 可见率和丢点范围有统计。

10–15 个好球足以判断算法方向和发现数据问题，但不足以形成稳定的最终 P95 精度声明。正式报告建议累计至少 30 个有效球次、300 个配对帧和 20 个有效三维球次。
