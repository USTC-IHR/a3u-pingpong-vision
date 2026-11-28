# 单帧视觉观测接口 v0.2

- 状态：单帧观测草案，未与控制侧联调。

```text
SingleFrameBallObservation:
  timestamp_ns          # 相机曝光时间戳
  frame_id              # 默认 D457_color_optical
  u_px
  v_px
  covariance_px         # 2x2
  position_camera_xyz   # 米，候选三维位置
  covariance_camera_xyz # 3x3，仅在深度可用时输出
  uncertainty_95_radius_m
  confidence_2d
  valid
  rejection_reason
```

## 约定

- 时间戳统一使用相机源时间戳。
- 单帧接口不输出速度、加速度、阶段或连续状态。
- `uncertainty_95_radius_m` 是传播模型估计；通过 Mocap 验证前不得标成实测精度。
- 没有任何一帧通过质量门限时，`valid=false`，不得沿用过时位置。
- 连续轨迹、物理模型和预测属于后续独立模块，不在本接口中隐式输出。
