# Hand-Eye Calibration

脱离 ROS 的机械臂-相机手眼标定工具。支持 **Eye-in-Hand** 和 **Eye-to-Hand** 两种模式。通过交互式 CLI 手动输入机械臂末端位姿，使用 ChArUco 标定板 + OpenCV 求解 AX=XB。

## 项目结构

```
calib/
├── hand_eye_calib.py      # 主入口，交互式 CLI
├── config.py              # 标定板参数、相机参数、路径配置
├── charuco_detector.py    # ChArUco 检测 + 相机内参标定
├── image_source.py        # 实时相机采集 + 文件加载
├── pose_input.py          # 4x4 矩阵输入与解析
├── solver.py              # AX=XB 求解器（5 种 OpenCV 方法）
├── result_io.py           # 结果保存、加载、报告生成
└── output/                # 输出目录
    ├── charuco_board.png
    ├── intrinsics.yaml
    ├── hand_eye_result.yaml
    ├── hand_eye_result.npy
    ├── calibration_report.txt
    └── samples/
```

## 环境依赖

- Python >= 3.8
- OpenCV >= 4.1.1（需要 contrib 模块，已兼容 4.1.1 ~ 4.10+ 新旧 API）

```bash
pip install opencv-contrib-python numpy pyyaml scipy
```

## 坐标系与原理

### Eye-in-Hand（眼在手上）

相机安装在机械臂末端，标定板固定在外部。求解 `T_cam2gripper`。

```
        base (基座坐标系)
         │
         │  T_gripper2base （用户手动输入）
         ▼
       gripper (末端法兰)
         │
         │  T_cam2gripper  ← 要标定的未知量
         ▼
       camera (相机，装在末端)
         │
         │  T_target2cam （自动计算）
         ▼
       target (标定板，固定不动)
```

### Eye-to-Hand（眼在手外）

相机固定在外部，标定板安装在机械臂末端。求解 `T_cam2base`。

```
        base (基座坐标系)
         │                    │
         │ T_gripper2base     │ T_cam2base ← 要标定的未知量
         │ （用户手动输入）      │
         ▼                    ▼
       gripper (末端法兰)    camera (相机，固定不动)
         │                    │
         │                    │ T_target2cam （自动计算）
       target (标定板，        │
         装在末端)             ▼
                           target (标定板)
```

两种模式的共同点：
- **输入 1**：每个位姿下的 `T_gripper2base`（4x4 齐次矩阵），从机械臂示教器读取
- **输入 2**：每个位姿下的图像，程序自动检测标定板并计算 `T_target2cam`
- **输出**：Eye-in-Hand → `T_cam2gripper`；Eye-to-Hand → `T_cam2base`

## 命令一览

| 命令 | 说明 |
|------|------|
| `python hand_eye_calib.py board` | 生成可打印的 ChArUco 标定板图片 |
| `python hand_eye_calib.py intrinsic` | 单独执行相机内参标定 |
| `python hand_eye_calib.py run` | Eye-in-Hand 标定（默认） |
| `python hand_eye_calib.py run --mode eye-to-hand` | Eye-to-Hand 标定 |
| `python hand_eye_calib.py run --no-live` | 仅从文件加载图片（无实时相机） |
| `python hand_eye_calib.py run --camera 1` | 指定相机设备号 |

## 使用流程

### 1. 生成并打印标定板

```bash
python hand_eye_calib.py board
```

在 `output/charuco_board.png` 生成 5x7 的 ChArUco 标定板。将其 **1:1 无缩放** 打印并贴在刚性平面上。

默认参数（可在 `config.py` 中修改）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHARUCO_SQUARES_X` | 5 | 横向方格数 |
| `CHARUCO_SQUARES_Y` | 7 | 纵向方格数 |
| `CHARUCO_SQUARE_LENGTH` | 0.04 m | 方格边长（必须与打印实际尺寸一致） |
| `CHARUCO_MARKER_LENGTH` | 0.03 m | ArUco 标记边长 |

> **重要**：打印后用尺子量方格实际边长，如果不是 4cm，需要修改 `CHARUCO_SQUARE_LENGTH` 和 `CHARUCO_MARKER_LENGTH`，否则标定结果的平移量会有比例误差。

### 2. 运行标定

```bash
python hand_eye_calib.py run                          # Eye-in-Hand（默认）
python hand_eye_calib.py run --mode eye-to-hand       # Eye-to-Hand
python hand_eye_calib.py run --no-live                # 无相机，图片从文件加载
python hand_eye_calib.py run --mode eye-to-hand --no-live  # Eye-to-Hand + 文件模式
```

程序分两个阶段进行：

#### 阶段一：相机内参标定

如果已有 `output/intrinsics.yaml`，会询问是否复用。否则进入内参采集：

```
[c] 从相机拍照  [f] 从文件加载图片  [d] 采集完毕  [q] 退出
```

- 从多个角度和距离拍摄标定板，建议 **10-20 张**
- 程序会自动检测角点并显示检测结果，确认后才纳入
- 输入 `d` 结束采集，自动计算内参并保存

#### 阶段二：手眼标定数据采集

进入交互菜单：

```
[a] 添加样本        [d] 删除上一个样本
[v] 查看所有样本    [c] 执行标定（需 >= 3 个样本）
[s] 保存样本数据    [q] 退出
```

每次添加样本（按 `a`）的步骤：

1. **获取图像**：从相机拍照（`c`）或从文件加载（`f`）
2. **自动检测**：程序检测 ChArUco 角点，显示叠加可视化，确认通过
3. **输入位姿**：手动输入当前机械臂末端的 4x4 齐次变换矩阵（gripper→base）

### 3. 位姿输入格式

输入 `T_gripper2base`，即末端在基座坐标系下的位姿，支持多种格式：

**逐行输入（每行 4 个数）：**

```
> 0.866  -0.500  0.000  0.300
> 0.500   0.866  0.000  0.150
> 0.000   0.000  1.000  0.400
> 0.000   0.000  0.000  1.000
```

**单行输入（16 个数，空格或逗号分隔）：**

```
> 0.866 -0.5 0 0.3, 0.5 0.866 0 0.15, 0 0 1 0.4, 0 0 0 1
```

**Numpy 风格：**

```
> [[0.866,-0.5,0,0.3],[0.5,0.866,0,0.15],[0,0,1,0.4],[0,0,0,1]]
```

程序会校验矩阵合法性（旋转矩阵正交性、行列式为 +1、末行为 [0,0,0,1]），不合法时给出警告并允许你决定是否继续使用。

### 4. 执行标定

采集足够样本后按 `c`，程序使用 OpenCV 的 5 种方法同时求解：

| 方法 | 说明 |
|------|------|
| Tsai | 经典两步法（旋转→平移） |
| Park | 李群方法 |
| Horaud | 四元数分解 |
| Andreff | 线性方法 |
| Daniilidis | 对偶四元数 |

程序会计算每种方法的一致性误差（AX=XB 残差），自动选择误差最小的作为最终结果。

## 输出文件

标定完成后结果保存在 `output/` 目录：

| 文件 | 内容 |
|------|------|
| `hand_eye_result.yaml` | 最终变换（矩阵、四元数、平移），各方法误差对比。Eye-in-Hand 为 cam2gripper，Eye-to-Hand 为 cam2base |
| `hand_eye_result.npy` | 4x4 变换矩阵（numpy 格式），方便代码直接加载 |
| `calibration_report.txt` | 文本标定报告，所有方法结果汇总 |
| `intrinsics.yaml` | 相机内参矩阵 + 畸变系数 |
| `samples/` | 每个样本的图像（PNG）、末端位姿、标定板位姿（numpy） |

### 在代码中加载结果

```python
import numpy as np
import yaml

# 加载 4x4 变换矩阵（两种模式通用）
T = np.load("output/hand_eye_result.npy")

# 从 YAML 读取完整信息
with open("output/hand_eye_result.yaml") as f:
    result = yaml.safe_load(f)

    if result["calibration_type"] == "eye-in-hand":
        T = np.array(result["cam2gripper_matrix"])
        quat = result["cam2gripper_quaternion_xyzw"]
    else:  # eye-to-hand
        T = np.array(result["cam2base_matrix"])
        quat = result["cam2base_quaternion_xyzw"]
```

## 采样技巧

### Eye-in-Hand

- 标定板固定不动，放在工作空间中相机能看到的位置
- 每次采样移动机械臂到不同位姿，让相机从不同角度拍标定板

### Eye-to-Hand

- 相机固定不动（三脚架或固定支架）
- 标定板安装在机械臂末端，每次采样移动机械臂让标定板出现在不同位置和角度

### 通用建议

- 尽量覆盖多种朝向（旋转变化比平移更重要）
- 避免所有位姿都在同一平面或同一朝向，否则求解会退化
- 样本数量建议 **15-20 个**，最少 3 个（但精度较差）
- 每个位姿下确保标定板完全在画面内，检测到足够多的角点（>= 4）

## 注意事项

1. `CHARUCO_SQUARE_LENGTH` 必须与打印出的标定板实际尺寸一致，否则平移量会有比例误差
2. 输入的 4x4 矩阵是 **gripper 相对于 base** 的变换（末端在基座坐标系下的位姿），不是反过来
3. 相机内参标定只需做一次，后续标定可复用 `intrinsics.yaml`
4. 如果更换相机或调整焦距/分辨率，需要重新标定内参
5. 所有采集数据保存在 `output/samples/`，可用于离线重新标定