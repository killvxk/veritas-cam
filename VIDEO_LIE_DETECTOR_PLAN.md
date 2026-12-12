# 视频多模态测谎分析工具 veritas_cam 执行计划

## Context
在空白工作区 `demo` 从零设计并开发一套纯本地运行的多模态视频测谎分析工具 `veritas_cam`。本机为 Windows 64 位无独立 GPU 环境，已安装 Python 3.14.10 与 `uv 0.13.10` 且未安装全局 `ffmpeg`，经实测 PyPI 全部核心依赖均提供原生 Windows 64 位预编译轮子且兼容 Python 3.12 至 3.14。最终交付基于 `uv` 管理的本地 Web 可视化分析台与命令行入口，支持上传录像、浏览器摄像头现场录制、单视频区间基线校准与独立平静基线视频对照、三大拍摄场景预设、时间轴问答分段标记与逐题风险对比、五模态客观信号分析、SQLite 本地持久化历史记录及离线单文件 HTML 报告导出。
## Approach
所有步骤按构建与测试递增顺序编排，每个核心分析模块先产出纯数学或数据结构级可测函数再衔接外部模型，确保无 GPU 环境下每步均可快速验证。

### 步骤 1：初始化 Python 工程、TLS 信任链与依赖配置
创建 `pyproject.toml`、`src/veritas/__init__.py`、`src/veritas/config.py` 与 `src/veritas/models.py`。
1. `pyproject.toml` 声明构建后端 `hatchling`，包名 `veritas-cam`，入口脚本 `veritas = "veritas.cli:main"`，锁定 `requires-python = ">=3.12"` 以直接复用本机 Python 3.14.10 无需额外下载解释器。运行时依赖固定为 `av>=13.0.0`、`opencv-python-headless>=4.10.0`、`mediapipe>=0.10.14`、`numpy>=2.0.0,<2.8`、`scipy>=1.13.0`、`faster-whisper>=1.1.0`、`truststore>=0.10.0`、`fastapi>=0.115.0`、`uvicorn[standard]>=0.32.0`、`python-multipart>=0.0.12`、`pydantic>=2.8.0`。开发依赖组 `dev` 包含 `pytest>=8.3.0` 与 `httpx>=0.27.0`。
2. 执行 `uv sync --dev` 建立可复现虚拟环境。
3. `src/veritas/config.py` 定义 `configure_tls()` 并在模块导入时调用 `truststore.inject_into_ssl()`，解决本机 Python 默认 OpenSSL 证书库访问 HuggingFace 触发 `CERTIFICATE_VERIFY_FAILED` 而 Windows 系统证书库可正常校验的实测问题。定义 `get_model_dir() -> Path` 默认 `.veritas_models` 与 `get_data_dir() -> Path` 默认 `.veritas_data` 供 SQLite 历史库与上传录像存放。定义 `FACE_LANDMARKER_URLS` 列表，首选实测直通的 Google 官方地址 `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`，备用 `https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task`，支持 `VERITAS_FACE_MODEL_PATH` 覆盖本地模型路径。定义默认 Whisper 模型 `DEFAULT_WHISPER_MODEL = "base"`、上传上限 `VERITAS_MAX_UPLOAD_MB = 300` 以及三大拍摄场景预设 `SCENE_PRESETS`：`standard_interview` 权重 `{"micro_expression": 0.26, "ocular_head": 0.18, "rppg": 0.18, "audio_prosody": 0.20, "linguistic": 0.18}`、`multi_person` 权重 `{"micro_expression": 0.24, "ocular_head": 0.18, "rppg": 0.14, "audio_prosody": 0.22, "linguistic": 0.22}` 与 `compressed_remote` 权重 `{"micro_expression": 0.22, "ocular_head": 0.18, "rppg": 0.06, "audio_prosody": 0.28, "linguistic": 0.26}`。
4. `src/veritas/models.py` 定义全部 Pydantic 数据契约，包括 `ScenePreset = Literal["standard_interview", "multi_person", "compressed_remote"]`、`FaceSelectionPolicy = Literal["largest", "left", "right", "center"]`、`BaselineMode = Literal["auto", "manual_segment", "external_video"]`、`QuestionKind = Literal["neutral", "critical", "control"]`、`QuestionMarker`、`QuestionComparisonRow`、`ModalitySummary`、`TimelinePoint`、`AnomalyEvent`、`TranscriptWord`、`TranscriptCue`、`TranscriptSegment`、`BaselineSpec`、`AnalysisReport`、`HistoryItemSummary`、`JobStatusResponse` 与 `RecalibrateRequest`。`RecalibrateRequest` 显式支持同时更新 `mode`、`baseline_start`、`baseline_end`、`scene_preset` 与 `qa_markers`。
### 步骤 2：实现流式音视频解码、手机旋转校正与演示样本生成器
创建 `src/veritas/media.py`，项目内无现成媒体处理模块故新建。
1. 定义 `MediaDecodeError(RuntimeError)` 与数据类 `VideoStreamMeta` 及 `AudioPayload`。禁止将全片所有解码帧一次性缓存进内存，改为流式迭代器 `iter_video_frames(video_path: Path, max_fps: float = 20.0, max_width: int = 640, max_duration_sec: float = 600.0)` 逐帧吐出 `(timestamp_sec, rgb_frame)`，保证 10 分钟视频内存占用稳定低于 80MB 且兼顾 20fps 的微表情与 rPPG 奈奎斯特采样要求。
2. 自动检测手机录像旋转元数据，读取视频流 `metadata.get("rotate")` 与帧侧数据 `DISPLAYMATRIX`，在输出 RGB 帧前自动执行 `cv2.rotate` 摆正，防止竖屏手机录像横向传入导致人脸检出失败。
3. 兼容 Chrome 与 Edge `MediaRecorder` 产出的 WebM 录像：不依赖可能缺失的 `container.duration`，统一以首帧 PTS 归零并按实际解码最大时间戳计算真实 `duration_sec`。
4. 实现 `extract_audio(video_path: Path, target_sr: int = 16000, max_duration_sec: float = 600.0) -> AudioPayload`，通过 `av.AudioResampler(format="fltp", layout="mono", rate=16000)` 输出 16kHz 单声道 `float32` 波形；文件损坏或无视频流时抛可读中文 `MediaDecodeError`，无音轨时安全返回 `audio_available = False`。
5. 实现 `generate_demo_video(output_path: Path, duration_sec: float = 20.0, fps: int = 20) -> Path`，结合 Windows 原生语音合成 SAPI 生成两段真实中文测试对白音频并编码为标准 MP4，前 8 秒为平静中性陈述，后段包含迟疑填充词、模糊回避、刻意强调诚实与音高停顿变化，并在画面中同步渲染脉搏色变提示用于界面联动验证。
### 步骤 3：实现视觉微表情、眼动、多脸主目标锁定与头部姿态分析器
创建 `src/veritas/analyzers/__init__.py` 与 `src/veritas/analyzers/visual.py`，项目内无现成视觉模块故新建。
1. 实现 `ensure_face_landmarker_model(model_dir: Path | None = None) -> Path`，优先读取 `VERITAS_FACE_MODEL_PATH`，其次检查缓存目录已存在且大于 1MB 的文件，否则按 `FACE_LANDMARKER_URLS` 顺序下载至 `.part` 临时文件并原子重命名。
2. 定义帧级观测数据类 `FrameObservation`，包含 `timestamp_sec: float`、`face_detected: bool`、`multi_face_detected: bool`、`ear: float`、`blendshapes: dict[str, float]`、`euler_deg: tuple[float, float, float]` 与 `skin_rgb: tuple[float, float, float] | None`。
3. 实现 `VisualAnalyzer` 类与流式方法 `analyze_stream(frame_iter, scene_preset="standard_interview", face_policy="largest", progress_cb=None)`，调用 `mp.tasks.vision.FaceLandmarker` 的 `RunningMode.VIDEO` 模式，`multi_person` 场景配置 `num_faces=4` 其余场景 `num_faces=2`，开启 `output_face_blendshapes=True` 与 `output_facial_transformation_matrixes=True`。将时间戳转为严格递增整数毫秒防止同毫秒报错；画面出现多张人脸时，首帧按 `face_policy` 选择最大、最左、最右或居中人脸，后续帧结合边界框面积与上一帧质心距离连续性锁定主受试者并标记 `multi_face_detected=True` 提醒用户。
4. 皮肤 ROI 提取基于 MediaPipe 478 关键点构建额头 `[109, 10, 338, 297, 299, 151, 69, 67]`、左颊 `[117, 118, 101, 36, 206, 207, 187, 123]` 与右颊 `[346, 347, 330, 266, 426, 427, 411, 352]` 多边形掩码，过滤亮度低于 40 或高于 235 的阴影和反光像素后计算帧均 RGB。
5. 眼部纵横比 EAR 基于左眼 `[33, 160, 158, 133, 153, 144]` 与右眼 `[362, 385, 387, 263, 373, 380]` 关键点计算，头部欧拉角使用 `scipy.spatial.transform.Rotation.from_matrix` 分解 4x4 变换矩阵左上 3x3 旋转子矩阵得到。
6. 严格采用已核实的 MediaPipe ARKit 52 维 Blendshapes 精确键名实现纯函数 `compute_visual_series(observations, duration_sec, fps)`：
   - `brow_tension` 映射 AU4：`0.5 * (browDownLeft + browDownRight) + 0.3 * browInnerUp`；
   - `lip_compression` 映射 AU15、AU23 与 AU24：`0.35 * 0.5 * (mouthPressLeft + mouthPressRight) + 0.25 * 0.5 * (mouthFrownLeft + mouthFrownRight) + 0.20 * mouthPucker + 0.20 * 0.5 * (mouthRollUpper + mouthRollLower)`；
   - `smile_asymmetry` 映射非杜兴假笑与不对称度：`0.6 * abs(mouthSmileLeft - mouthSmileRight) + 0.4 * max(0.0, 0.5 * (mouthSmileLeft + mouthSmileRight) - 0.5 * (cheekSquintLeft + cheekSquintRight))`；
   - `gaze_aversion` 取 `eyeLookOutLeft`、`eyeLookInRight`、`eyeLookInLeft`、`eyeLookOutRight`、`eyeLookUpLeft`、`eyeLookUpRight`、`eyeLookDownLeft`、`eyeLookDownRight` 最大值；
   - `micro_impulse` 对 `browDownLeft`、`browDownRight`、`browInnerUp`、`noseSneerLeft`、`noseSneerRight`、`mouthPressLeft`、`mouthPressRight`、`mouthFrownLeft`、`mouthFrownRight`、`mouthShrugUpper`、`mouthStretchLeft`、`mouthStretchRight` 与 `mouthClose` 的合成紧张度序列扣除 1.5 秒滑窗中位数，仅统计持续 0.04 秒至 0.55 秒的瞬时正向脉冲峰值。
   同时输出基于 `eyeBlink > 0.45` 或 `EAR < 0.21` 经 120ms 去抖的秒级眨眼率与 3 秒滑窗反弹、头部角速度以及每秒人脸检出置信度。人脸检出率低于 20% 时标记视觉不可用。
### 步骤 4：实现非接触式 POS 心率与心率变异性分析器
创建 `src/veritas/analyzers/rppg.py`，项目内无现成 rPPG 实现故新建。
1. 实现 `RPPGAnalyzer` 类与核心函数 `analyze_rppg(skin_rgb: np.ndarray, timestamps_sec: np.ndarray, duration_sec: float, fps: float) -> RPPGAnalysisResult`。
2. 质量与边界前置检查：有效人脸帧占比低于 0.5、有效时长短于 6.0 秒或平均帧率低于 12.0fps 时，直接返回 `available=False`、`confidence=0.0` 及中文说明。
3. 非均匀帧时间重采样：将有效 `skin_rgb` 线性插值到恒定采样率 `fs = min(max(fps, 15.0), 30.0)` 均匀网格，屏蔽超过 1.0 秒连续丢脸的区间防止频谱伪影。
4. POS 皮肤正交平面投影算法：按 Wang 2016 IEEE TBME 定义滑窗长度 `l = max(16, int(round(1.6 * fs)))`，逐窗执行时间均值归一化 `C_n = C / (mean(C) + 1e-8)`，乘以投影矩阵 `[[0, 1, -1], [-2, 1, 1]]` 得 `S`，按 `alpha = std(S[0]) / (std(S[1]) + 1e-8)` 合成 `P = S[0] + alpha * S[1]`，标准化后重叠相加至脉搏波 `H`。
5. 带通滤波、边界钳制滑窗谱估计与三次样条 HRV：使用 4 阶零相移巴特沃斯带通滤波器 `0.7Hz` 至 `3.0Hz` 处理 `H`。按 8 秒滑窗、1 秒步长加汉宁窗做补零 FFT，视频首尾不足半窗的秒数使用钳制窗口 `[0, 8s]` 与 `[duration - 8s, duration]` 并轻微下调边界置信度。在 `0.75Hz` 至 `2.8Hz` 搜索主峰得 `bpm`，以主峰正负 `0.15Hz` 能量与 `0.5Hz` 至 `4.0Hz` 其余频段能量之比计算 `snr_db` 并映射为置信度。计算 RMSSD 前先通过三次样条将滤波后脉搏波上采样至 100Hz 消除 20fps 带来的 50ms 量化误差，仅在 `snr_db > 1.5 dB` 时提取 `0.35s` 至 `1.4s` 生理峰间期计算 10 秒滑窗 RMSSD，rPPG 融合内部权重设为心率变化 0.75 与 HRV 下降 0.25。
### 步骤 5：实现基于 YIN 基频的语音副语言声学压力分析器
创建 `src/veritas/analyzers/audio.py`，项目内无现成声学模块故新建。
1. 实现 `AudioAnalyzer` 类与函数 `analyze_audio(samples: np.ndarray, sample_rate: int, duration_sec: float) -> AudioAnalysisResult`。
2. 静音或无音轨处理：当 `samples.size == 0` 或峰值振幅低于 `1e-4` 时返回 `available=False`、`confidence=0.0`。
3. 预处理与短时帧特征：先经过 65Hz 二阶巴特沃斯高通滤波消除工频交流声与麦克风低频震动。采用 40ms 帧长、20ms 步长计算短时能量分贝 `rms_db`，以第 15 百分位噪声底抬升 8dB 且不低于 `-45dB` 作为自适应 VAD 阈值。
4. YIN 累积均值归一化差分函数 CMNDF 基频估计：在 `75Hz` 至 `400Hz` 对应延迟区间搜索首个低于阈值 `0.15` 的局部极小值并做抛物线插值，彻底避免传统自相关法常见的半频倍频跳变，再经 3 帧中值滤波平滑。
5. 仅在连续相邻浊音帧且相邻基频比值处于 `0.7` 至 `1.4` 的同音节片段内计算周期微扰 `jitter_pct` 与振幅微扰 `shimmer_pct`，防止词边界断层造成虚假微扰飙升；按 1 秒网格汇总基频均值、基频标准差、声音能量、话轮内静音停顿比以及基于能量包络峰的音节速率近似，每秒置信度由有效语音占比决定。
### 步骤 6：实现本地 faster-whisper 转写与中英文非重叠分词语言学分析器
创建 `src/veritas/analyzers/linguistic.py`，项目内无现成 ASR 与文本分析模块故新建。
1. 延迟单例加载器 `get_whisper_model(model_size: str = "base") -> WhisperModel`，调用前确保已执行 `configure_tls()`，使用 `threading.Lock` 保护，实例化参数固定为 `device="cpu"`、`compute_type="int8"` 与 `download_root=str(get_model_dir() / "whisper")`。
2. 定义纯文本分析函数 `analyze_transcript_segments(segments: list[TranscriptSegment], duration_sec: float) -> LinguisticAnalysisResult`，采用最长匹配非重叠分词避免子串误伤：英文按单词边界正则 `\b[a-z']+\b` 及多词短语边界匹配；中文优先掩码多字词组再扫描单字，并显式排除 `我们` 与 `咱们` 仅保留第一人称单数 `我`、`本人`、`自己`，统一以有效词元数 `len(en_words) + len(cjk_chars) / 1.5` 归一化中英文密度。内置 Newman 2003 欺骗语言学双语词类包含认知填充迟疑词、模糊回避疏离词、刻意强调诚实发誓词、否定防御词及第一人称单数代词，同时基于词级时间戳统计句内超过 `0.45s` 的迟疑断顿与句间超过 `1.0s` 的应答延迟。
3. 无语音秒置信度隔离：仅将语言学特征与正置信度映射到存在转写片段的秒数区间，无人说话的静音秒强制设为 `linguistic_confidence = 0.0`，避免把沉默误判为第一人称代词缺失。
4. 实现 `LinguisticAnalyzer.analyze(samples, sample_rate, duration_sec, enable_asr=True, model_size="base", language=None)`，在关闭 ASR、无音轨或下载推理异常时捕获并返回 `available=False` 与可读中文原因，管线无缝降级为四模态。
### 步骤 7：实现个体基线校准、场景预设与五模态融合评分引擎
创建 `src/veritas/fusion.py`，项目内无现成融合引擎故新建。
1. 定义 `RawFeatureBundle` 持有五模态 1 秒对齐原始特征字典、各模态秒级置信度序列、可用状态、多脸告警与转写片段列表，并提供 `to_dict()` 与 `from_dict()` 序列化方法以便存入 SQLite 并在重启后继续支持毫秒级重算与问答分段更新。
2. 实现 `select_auto_baseline(bundle: RawFeatureBundle, duration_sec: float) -> tuple[float, float]`：在视频前 40% 时长内滑动长度为 `max(4.0, min(12.0, duration_sec * 0.20))` 秒的窗口，挑选人脸检出率最高且原始视觉与能量方差最小的平稳窗口作为自动基线区间；视频短于 6 秒时默认取前半段。
3. 实现 `BaselineCalibrator` 与 `DeceptionScorer.score(bundle, baseline_bundle=None, baseline_mode="auto", baseline_start=None, baseline_end=None, scene_preset="standard_interview", qa_markers=None) -> AnalysisReport`。
   - 优先级顺序：`baseline_mode == "external_video"` 且存在 `baseline_bundle` 时从独立基线视频全部有效秒计算基线中位数与 `1.4826 * MAD` 稳健尺度；`baseline_mode == "manual_segment"` 且区间有效时按 `[baseline_start, baseline_end]` 切片；其余情况调用 `select_auto_baseline`。每项子特征配置最小尺度下限防止静止基线除零爆炸。
   - 方向化稳健 Z 分数：紧张与压力类特征取正向偏移 `clip((x - m) / s, 0, 5)`；心率变异性 RMSSD 与第一人称单数代词占比取负向下降 `clip((m - x) / s, 0, 5)`；眨眼率、头部运动速度与语速因高认知负荷可能表现为抑制僵直或亢奋抖动，取双向偏移 `clip(abs(x - m) / s, 0, 5)`。
   - 场景预设权重融合：按 `SCENE_PRESETS[scene_preset]` 取五模态基础权重乘以当前秒置信度动态归一化加权，单模态映射公式 `score_m = 100 * (1 - exp(-0.45 * Z_m))`。同一秒至少两个独立模态超过 55 分时叠加最高 10 分多模态协同加成，仅单一模态飙升而至少两个高置信度模态低于 30 分时乘以 `0.85` 抑制单通道误报。
   - 异常事件与逐题对比表：将连续 `overall_score >= 58` 片段合并为 `AnomalyEvent` 并生成中文诱因摘要；若传入 `qa_markers`，按每个问答区间聚合 `QuestionComparisonRow`，输出均分、峰值分、相对基线均值增量 `delta_vs_baseline`、风险等级、触发模态与对应转写摘录。风险等级划分为 0 至 39 平稳接近基线、40 至 64 轻中度认知负荷波动、65 至 100 多模态显著偏离基线，并在报告顶部注入科学免责声明。

### 步骤 8：实现 SQLite 本地历史库、任务管线、离线 HTML 报告、FastAPI 服务与 CLI
创建 `src/veritas/storage.py`、`src/veritas/pipeline.py`、`src/veritas/report.py`、`src/veritas/api.py` 与 `src/veritas/cli.py`。
1. `src/veritas/storage.py` 实现基于标准库 `sqlite3` 与 WAL 模式的 `HistoryStore(data_dir: Path)`，表 `jobs` 持久化保存 `job_id`、`title`、`status`、`progress`、`stage`、`error`、`scene_preset`、`video_path`、`baseline_video_path`、`duration_sec`、`overall_score`、`risk_level`、`raw_bundle_json`、`baseline_bundle_json`、`report_json`、`qa_markers_json`、`created_at` 与 `updated_at`。提供 `upsert_job`、`get_job`、`list_history`、`update_recalibration` 与 `delete_job`，删除操作同时彻底清理数据库记录与 `uploads/<job_id>/` 目录原始录像。
2. `src/veritas/pipeline.py` 实现 `analyze_video_bundle(video_path, scene_preset, face_policy, enable_asr, whisper_model, language, progress_cb) -> RawFeatureBundle` 以及接入 `HistoryStore` 的 `JobManager`，使用 `concurrent.futures.ThreadPoolExecutor(max_workers=2)` 异步执行任务，实时将进度与结果写入 SQLite，服务重启后历史记录仍可回看、重算与导出。
3. `src/veritas/report.py` 实现 `render_html_report(report: AnalysisReport) -> str`，生成零外链、零 CDN 的单文件深色主题 HTML 报告，内置纯 SVG 多模态时间轴曲线、五模态得分卡片、问答分段逐题对比表、高风险事件证据表、带高亮词标记的完整语音转写文本与科学方法说明。
4. `src/veritas/api.py` 挂载静态资源目录并暴露接口：`GET /`、`GET /api/health`、`GET /api/history`、`POST /api/analyze`、`POST /api/demo`、`GET /api/jobs/{job_id}`、`GET /api/jobs/{job_id}/video`、`POST /api/jobs/{job_id}/recalibrate`、`GET /api/jobs/{job_id}/report.html` 与 `DELETE /api/jobs/{job_id}`。`POST /api/analyze` 支持 `video`、可选 `baseline_video`、`scene_preset`、`face_policy`、`baseline_start`、`baseline_end`、`enable_asr`、`whisper_model`、`language` 与 `title`，超 `VERITAS_MAX_UPLOAD_MB` 返回 HTTP 413 明确中文错误。
5. `src/veritas/cli.py` 提供 `veritas serve --host 127.0.0.1 --port 8765` 与 `veritas analyze <video> [--baseline <video>] [--preset standard_interview|multi_person|compressed_remote] [--out report.html] [--no-asr]`。

### 步骤 9：实现交互式本地 Web 可视化分析台
创建 `src/veritas/static/index.html`、`src/veritas/static/styles.css` 与 `src/veritas/static/app.js`，纯原生 HTML、CSS 与 ES Module JavaScript 实现，零构建工具、零外部 CDN，完全离线可用。
1. 顶栏展示工具标题、健康状态灯、“历史记录”侧边抽屉按钮、“科学原理与指标解读”抽屉以及“一键演示样本”按钮。历史抽屉从 `GET /api/history` 加载全部已保存分析记录，支持一键回看历史报告或点击删除彻底清除记录与录像。
2. 输入区提供两个切换标签页：
   - “上传录像分析”标签支持拖拽或选择待测视频、可选上传独立平静基线视频、选择拍摄场景预设与多人同框主受试者位置策略、开关语音转写并选择 Whisper 模型 `tiny`/`base`/`small` 与语言提示；
   - “摄像头现场录制”标签调用浏览器 `navigator.mediaDevices.getUserMedia` 预览音视频流，配合 `MediaRecorder` 录制并在录制过程中显示前 8 秒平静基线采集倒计时提示，停止后自动将录制的 WebM 片段提交 `/api/analyze`；无摄像头或拒绝权限时给出友好中文提示而不报错。
3. 结果仪表盘包含：
   - 左侧 HTML5 `<video>` 播放器、基线模式与起止秒数双输入滑块、场景预设即时切换下拉框、“应用基线与预设并重算”按钮、恢复独立基线视频按钮以及“导出离线 HTML 报告”和“删除此记录”按钮；
   - 右侧综合风险仪表盘数值、风险分级徽章、五模态得分与信号质量置信度卡片、多脸告警提示条以及科学免责声明；
   - 全宽多轨道 Canvas 时间轴图表，绘制综合风险曲线与可切换的五模态分曲线、半透明基线区间底色、彩色问答分段色带、红色异常片段高亮区与实时播放游标，点击时间轴任意位置即同步跳转 `<video>` 播放进度；
   - “时间轴问答分段标记与逐题对比”面板，支持按当前播放时刻或输入起止秒数新增中性问题、关键问题或对照问题标记，支持一键将中性问题区间设为基线并实时展示逐题均分、峰值分、基线增量与触发模态对比表；
   - 底部双栏分别展示可点击跳转的“异常事件证据链卡片”与带中英文欺骗语言标签高亮的“同步语音转写面板”。

### 步骤 10：编写自动化测试套件并完成端到端实机验证
创建 `tests/conftest.py`、`tests/test_media.py`、`tests/test_visual.py`、`tests/test_rppg.py`、`tests/test_audio.py`、`tests/test_linguistic.py`、`tests/test_fusion.py` 与 `tests/test_api_and_report.py`。

## Critical files & anchors
- `pyproject.toml` 与 `src/veritas/config.py`：锁定 `>=3.12` 依赖边界、通过 `truststore.inject_into_ssl()` 修复本机 Windows TLS 证书校验、定义三大场景预设与双源模型地址。
- `src/veritas/media.py`：流式视频帧解码防止长视频内存溢出、手机旋转元数据自动摆正与浏览器 WebM 无时长头兼容。
- `src/veritas/analyzers/visual.py`：MediaPipe FaceLandmarker 多脸主目标连续性追踪、478 点皮肤 ROI 掩码及核实后的 ARKit 52 维 Blendshapes 精确映射。
- `src/veritas/analyzers/rppg.py` 与 `src/veritas/analyzers/audio.py`：非均匀帧重采样 POS 算法加三次样条 100Hz HRV，以及 YIN CMNDF 防倍频基频与同音节微扰计算。
- `src/veritas/fusion.py` 与 `src/veritas/storage.py`：三种基线模式优先级、场景预设加权、问答分段逐题对比及 SQLite WAL 持久化重算闭环。

## Verification
1. 单元测试与集成测试：在工作区 `demo` 运行 `uv run pytest tests/ -v`，所有测试全部通过，且显式覆盖以下新行为与边界输入：
   - `test_media.py`：合成带音轨 MP4 正确流式解封装出 RGB 帧与 16kHz 音频；带 90 度旋转元数据的视频自动摆正尺寸；无音轨 MP4 返回 `audio_available=False`；损坏文件抛出 `MediaDecodeError`。
   - `test_visual.py`：构造含眨眼抑制与反弹、不对称假笑、微表情脉冲与头部抖动的 `FrameObservation` 序列，验证对应指标在异常区间显著高于基线；多脸帧序列按策略稳定锁定主受试者并触发 `multi_face_detected`；验证 `FaceLandmarker` 模型加载与真实帧推理可执行。
   - `test_rppg.py`：构造 20fps 非均匀抖动时间戳前 10 秒 72 BPM 与后 10 秒 108 BPM 正弦调制 RGB 皮肤信号，验证提取心率与真值误差小于 3.0 BPM 且置信度大于 0.5；纯高斯白噪声信号置信度低于 0.25；低于 12fps 或短于 6 秒输入安全返回 `available=False`。
   - `test_audio.py`：构造 140Hz 平稳语音与 210Hz 带微扰停顿语音，验证 YIN 基频无倍频跳变且 F0 升高、Jitter 增大与停顿比上升；静音输入返回 `available=False`。
   - `test_linguistic.py`：构造中英文基线与压力转写片段，验证 `我们` 不被误计为第一人称单数 `我`、静音秒置信度为 0、迟疑填充词与模糊回避及刻意强调诚实均被检出并拉高风险分；`enable_asr=False` 安全降级。
   - `test_fusion.py`：验证自动基线、手工区间重算、独立基线视频对照、三大场景预设权重差异、多模态协同加分与单模态异常抑制、`qa_markers` 逐题风险对比表计算以及 `RawFeatureBundle` 序列化往返一致性。
   - `test_api_and_report.py`：通过 FastAPI TestClient 跑通 `/api/health`、`/api/demo`、双视频 `/api/analyze`、轮询 `/api/jobs/{id}`、`GET /api/history` 跨实例化 SQLite 持久读取、`/api/jobs/{id}/recalibrate` 更新基线预设与问答标记、`/api/jobs/{id}/video` Range 响应、`/api/jobs/{id}/report.html` 包含 SVG 曲线与逐题对比表，以及 `DELETE /api/jobs/{id}` 彻底清除数据库记录与磁盘录像文件。
2. 真实 Web 服务与无头浏览器端到端验收：在工作区后台启动 `uv run veritas serve --host 127.0.0.1 --port 8765`，用真实浏览器访问 `http://127.0.0.1:8765/`，触发“一键演示样本”分析直至完成，验证控制台零报错、页面渲染出综合风险分与 Canvas 多模态时间轴、新增两条问答分段标记并验证逐题对比表即时刷新、切换场景预设与基线重算、打开历史抽屉确认记录已落库且导出离线 HTML 报告返回 HTTP 200 并包含 SVG 曲线与逐题表，检查渲染截图后停止临时服务。

## Assumptions & contingencies
- 模型与网络：`configure_tls()` 接入 Windows 系统信任库后，实测 Google 官方 `face_landmarker.task` 与 HuggingFace `Systran/faster-whisper-base` 均可直连返回 HTTP 200；若用户离线部署，支持环境变量 `VERITAS_FACE_MODEL_PATH` 与 `VERITAS_MODEL_DIR` 指向预缓存目录，且缺失 Whisper 时自动透明降级为四模态不阻断使用。
- 演示音频生成：`generate_demo_video` 优先调用 Windows 原生语音合成 SAPI 生成真实中文基线与压力对白供 Whisper 实测转写；若 SAPI 在精简系统不可用，自动回退为双频段可控谐波语音与停顿波形确保演示与测试零依赖稳定运行。
- 默认配置：`POST /api/demo` 默认启用快速信号分析并在前端提供 Whisper 转写勾选开关，首次点击即可数秒内展示完整交互界面。
