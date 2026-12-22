# carla_example · 基于 CARLA 的直播回放虚实结合系统

在 [CARLA 0.9.13](https://carla.org/) 仿真环境中实现**手动控制 / 自动控制、场景交通流生成、录制与回放、多传感器采集与实时推流**的驾驶仿真工具集。既可以在本地通过 pygame 窗口交互，也可以配合 [SafeCereBro](https://github.com/luoxinglan/SafeCereBro) 前后端把传感器图像与车辆状态实时推送到网页端，用于自动驾驶算法效果的虚实结合展示。

> 基于 CARLA 官方 PythonAPI 示例脚本（`carla/`、`examples/`、`util/`）二次开发，主要工作在 **`mycarla/`** 目录。

## 功能特性

- **手动/自动控制**：`mycarla/world/manual_control_my.py` 在 CARLA 官方 manual control 基础上扩展地图加载、录制/回放与车辆追踪；`mycarla/automatic_control_my.py` 运行自动驾驶脚本并向后端传输传感器图像流与数据流。
- **交通流生成**：`mycarla/world/generate_traffic_my.py` 加载指定地图并生成同步交通流。
- **录制与回放**：`mycarla/replay/process_log.py`、`record_replay.py` 将 CARLA recorder 二进制记录解析为可读记录，并支持按帧回放；`mycarla/routes/routes_recorder.py` 记录和读取行驶路径。
- **多传感器采集**：`mycarla/sensors/` 下包含 RGB、LiDAR、语义分割相机与多路相机可视化脚本，支持拼接图像与上传到后端 FastAPI 服务。
- **车辆状态追踪**：`car_tracker.py` / `car_tracker_new.py` / `tracker_sensors_sum.py` 采集速度、加速度、TTC、油门开度、刹车、方向盘转角等遥测数据。

## 效果展示

![demo1](https://github.com/user-attachments/assets/e281edb4-bd1d-4d12-8428-6c6e314df9c7)

![demo2](https://github.com/user-attachments/assets/ad1d1ad6-dc64-4ae3-ace6-3213577dcd85)

## 快速开始

### 环境要求

- Ubuntu（推荐 20.04/22.04）
- Python 3.8
- CARLA 0.9.13（服务端 + PythonAPI）

### 安装与启动

```bash
git clone https://github.com/luoxinglan/carla_example.git
cd carla_example

# 安装 Python 依赖
pip install -r requirements.txt

# 配置 CARLA PythonAPI（示例）
export CARLA_ROOT=/path/to/CARLA_0.9.13
export PYTHONPATH=$PYTHONPATH:$CARLA_ROOT/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:$CARLA_ROOT/PythonAPI/carla/agents
export PYTHONPATH=$PYTHONPATH:$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.13-py3.8-linux-x86_64.egg

# 终端 1：启动 CARLA 服务
$CARLA_ROOT/CarlaUE4.sh -quality-level=Low

# 终端 2：生成交通流
python ./mycarla/world/generate_traffic_my.py

# 终端 3：pygame 窗口手动控制 / 回放
python ./mycarla/world/manual_control_my.py

# 或：自动控制 + 推流到 SafeCereBro 后端（需要先启动 FastAPI）
python ./mycarla/automatic_control_my.py
```

一键启动脚本（CARLA + 传感器回放）：

```bash
CARLA_ROOT=/path/to/CARLA_0.9.13 ./carla_simulator.sh
```

## 项目结构

```text
carla_example/
├── carla/                   # CARLA PythonAPI（0.9.13 示例代码）
├── examples/                # CARLA 官方示例脚本
├── util/                    # CARLA 辅助工具
├── mycarla/                 # 本项目主要扩展
│   ├── world/
│   │   ├── generate_traffic_my.py  # 加载地图、生成交通流
│   │   └── manual_control_my.py    # pygame 手动控制、录制与回放
│   ├── sensors/             # 多传感器采集/可视化、车辆状态追踪
│   ├── replay/              # 回放记录解析、加载与回放
│   ├── routes/              # 路径记录与读取
│   ├── logs/                # 示例回放记录（record0227 / vehicle_status0227 等）
│   ├── automatic_control_my.py     # 自动驾驶 + 推流到后端
│   └── run_scripts.py
├── carla_simulator.sh       # 一键启动 CARLA + 传感器回放
├── requirements.txt
└── python_api.md            # CARLA PythonAPI 文档
```

## 说明与后续可优化项

- 运行依赖 CARLA 0.9.13 与 Python 3.8；CARLA 服务路径、端口在不同机器上需按实际环境调整。
- 示例日志文件较大（`mycarla/logs` 约 77MB），后续可改为按需下载或使用外部存储。
- 部分脚本仍保留绝对路径与调试输出，后续可统一为命令行参数/环境变量配置。
- 可补充单元测试与更详细的 API 文档，方便复现和二次开发。

## License

基于 CARLA 官方 PythonAPI 示例（MIT License）。
