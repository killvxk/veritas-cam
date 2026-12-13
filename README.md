# Veritas Cam

> 纯本地运行的多模态视频测谎与认知负荷分析台。

Veritas Cam 面向访谈、问询与远程会议录像：给定一段视频，工具在本机完成音视频解码，提取微表情、眼动与头部姿态、非接触脉搏、语音副语言和语言学五类信号，按受试者自身的平静基线做稳健归一化，输出逐秒风险曲线、问答分段对比和可离线归档的 HTML 报告。

视频、音频、基线与分析结果都留在本机，不依赖云端服务。

## 功能

- **五模态融合**：MediaPipe 52 维面部动作单元、EAR/视线/头部角速度、POS rPPG 心率与 RMSSD、YIN 基频与声学微扰、Whisper 转写与欺骗语言学线索。
- **个体基线校准**：自动挑选平静窗口，也支持手动区间和独立基线视频。
- **场景预设**：标准访谈单人近景、多人同框访谈、远程会议与压缩视频，三套权重分别侧重不同模态。
- **问答分段**：在时间轴上标记中性、关键或对照问题，实时生成逐题均分、峰值、基线增量与触发模态对比表。
- **历史与重算**：SQLite WAL 本地持久化，修改基线或场景预设后无需重新解码即可重算。
- **离线报告**：单文件 HTML，内联 SVG 时间轴、五模态卡片、逐题对比、异常事件证据链与高亮转写，零外部 CDN。
- **两种入口**：浏览器可视化台与 `veritas analyze` 命令行。
- **现场录制**：浏览器 MediaRecorder 直接录制 WebM 并提交分析。
- **一键演示**：内置合成问答样本，首次打开即可走通完整分析流程。

## 五模态

| 模态 | 主要信号 | 实现要点 |
| --- | --- | --- |
| 面部微表情 | 皱眉张力、抿唇压迫、微笑不对称、微表情脉冲 | MediaPipe FaceLandmarker 52 维 blendshapes 与 ARKit 映射 |
| 眼动与头部姿态 | 眨眼率与反弹、视线回避、头部角速度 | 478 点关键点 EAR、注视方向与欧拉角 |
| 非接触脉搏 | 心率 BPM、心率变异 RMSSD | 皮肤 ROI 与 POS 正交平面投影，100Hz 三次样条重采样 |
| 语音副语言 | 基频均值与抖动、Jitter、Shimmer、停顿、语速 | YIN CMNDF 基频估计与浊音段微扰 |
| 语言学 | 迟疑填充、模糊回避、强调诚实、否定防御、第一人称单数 | faster-whisper 本地转写与中英文线索词典 |

融合层对每个特征相对基线计算中位数与 `1.4826 × MAD` 稳健尺度，按场景预设权重和逐秒置信度加权，输出 0–100 的综合偏离分，并给出“平稳接近基线 / 轻中度认知负荷波动 / 多模态显著偏离基线”三级判读。

## 快速开始

### 环境

- Python 3.12 及以上，实测兼容 3.12–3.14。
- 无需独立 GPU，CPU 即可推理。
- 无需系统安装 ffmpeg，音视频解码由 PyAV 自带。
- 开发与实测环境为 Windows 64 位；代码没有绑定 Windows 专有接口，演示音频在非 Windows 环境会自动回退为确定性谐波合成。

首次启用相关模态时会按需下载模型：MediaPipe FaceLandmarker 与 Whisper，默认 `base`。模型缓存后即可完全离线运行。

### 安装

```bash
git clone https://github.com/killvxk/veritas-cam.git
cd veritas-cam
uv sync --dev
```

### 启动 Web 分析台

```bash
uv run veritas serve --host 127.0.0.1 --port 8765
```

浏览器打开 `http://127.0.0.1:8765/`。页面提供上传录像、摄像头现场录制、一键演示样本、历史抽屉、场景预设、问答标记与报告导出。

### 命令行分析

```bash
# 基础分析并导出离线 HTML
uv run veritas analyze ./video.mp4 --out report.html

# 使用独立平静基线视频，并指定多人同框场景
uv run veritas analyze ./video.mp4 --baseline ./calm.mp4 --preset multi_person --face-policy center --out report.html

# 手动指定基线区间，关闭语音转写，额外导出 JSON
uv run veritas analyze ./video.mp4 --baseline-start 0 --baseline-end 8 --no-asr --json-out result.json
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--baseline` | 独立平静基线视频 |
| `--preset` | `standard_interview`、`multi_person`、`compressed_remote` |
| `--face-policy` | 多人画面主受试者策略：`largest`、`left`、`right`、`center` |
| `--baseline-start` / `--baseline-end` | 手动基线区间，单位秒 |
| `--out` / `--json-out` | 导出 HTML 报告或 JSON 结果 |
| `--no-asr` | 关闭 Whisper 转写，降级为四模态 |
| `--whisper-model` | `tiny`、`base`、`small`、`medium` |
| `--language` | 语音语言提示，如 `zh`、`en` |

## 配置

所有配置都可以通过环境变量覆盖：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `VERITAS_DATA_DIR` | 当前目录下 `.veritas_data` | SQLite 历史库与上传录像 |
| `VERITAS_MODEL_DIR` | 当前目录下 `.veritas_models` | FaceLandmarker 与 Whisper 缓存 |
| `VERITAS_FACE_MODEL_PATH` | 空 | 离线 `face_landmarker.task` 路径 |
| `VERITAS_MAX_UPLOAD_MB` | `300` | 单文件上传上限，单位 MB |

`veritas serve --data-dir <path>` 可以单独覆盖本次运行的数据目录。

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | Web 分析台 |
| GET | `/api/health` | 版本、TLS、上传上限、可用模型与场景预设 |
| GET | `/api/history` | 历史任务列表 |
| POST | `/api/analyze` | 上传视频与可选基线视频，创建分析任务 |
| POST | `/api/demo` | 生成并分析内置演示样本 |
| GET | `/api/jobs/{job_id}` | 任务状态与报告 |
| GET | `/api/jobs/{job_id}/video` | 回放原始录像 |
| POST | `/api/jobs/{job_id}/recalibrate` | 修改基线、场景预设或问答标记后重算 |
| GET | `/api/jobs/{job_id}/report.html` | 离线 HTML 报告 |
| DELETE | `/api/jobs/{job_id}` | 删除记录、报告与磁盘录像 |

## 项目结构

```text
src/veritas/
├── analyzers/
│   ├── visual.py       # 微表情、眼动、头部姿态
│   ├── rppg.py         # POS rPPG 与 HRV
│   ├── audio.py        # YIN 基频与声学微扰
│   └── linguistic.py   # Whisper 转写与语言学线索
├── api.py              # FastAPI 服务与静态页面
├── cli.py              # serve / analyze 命令行
├── config.py           # 路径、场景预设、上传限制
├── fusion.py           # 基线校准与五模态融合评分
├── media.py            # 流式解码、旋转校正、演示样本
├── models.py           # Pydantic 数据契约
├── pipeline.py         # 任务编排与后台线程池
├── report.py           # 离线单文件 HTML 报告
├── storage.py          # SQLite WAL 历史库
└── static/             # 原生 HTML/CSS/JS 分析台
tests/                  # 28 个 pytest 用例
```

## 测试

```bash
uv run pytest tests/ -v
```

测试覆盖媒体解码与手机旋转、微表情与多脸锁定、rPPG 抗噪与低帧率降级、YIN 基频与静音处理、语言学边界、三种基线模式与场景权重、FastAPI 全链路以及 HTML 报告导出。

## 设计文档

- `DESIGN.md`：视觉与交互设计系统契约。
- `VIDEO_LIE_DETECTOR_PLAN.md`：完整实现计划、算法细节与验收标准。

## 已知限制

- 单次分析默认只处理视频前 600 秒，长视频请先截取关键片段。
- 结果是相对受试者自身基线的生理唤醒与认知负荷偏离，不是绝对意义上的测谎定论；单一指标波动可能来自紧张、疲劳、光照或环境噪音。
- 单人正脸、光照稳定、音画同步的素材效果最好；多人场景需要选择合适的主受试者策略。

## 许可证

MIT License，见 `LICENSE`。
