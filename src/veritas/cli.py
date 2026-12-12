from __future__ import annotations

import argparse
import sys
from pathlib import Path

from veritas.config import DEFAULT_WHISPER_MODEL, SCENE_PRESETS, configure_tls
from veritas.fusion import DeceptionScorer
from veritas.models import BaselineMode
from veritas.pipeline import analyze_video_bundle
from veritas.report import render_html_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veritas",
        description="Veritas Cam 本地多模态视频生理与认知负荷分析工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="启动本地 Web 可视化分析台")
    serve_p.add_argument("--host", default="127.0.0.1", help="监听主机地址，默认 127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8765, help="监听端口，默认 8765")
    serve_p.add_argument("--data-dir", default=None, help="历史数据库与录像目录路径")

    analyze_p = sub.add_parser("analyze", help="命令行分析单个视频并输出报告")
    analyze_p.add_argument("video", help="待测视频文件路径")
    analyze_p.add_argument("--baseline", default=None, help="可选独立平静基线视频路径")
    analyze_p.add_argument(
        "--preset",
        choices=list(SCENE_PRESETS.keys()),
        default="standard_interview",
        help="拍摄场景预设",
    )
    analyze_p.add_argument(
        "--face-policy",
        choices=["largest", "left", "right", "center"],
        default="largest",
        help="多人画面主受试者锁定策略",
    )
    analyze_p.add_argument("--baseline-start", type=float, default=None, help="手动基线开始秒数")
    analyze_p.add_argument("--baseline-end", type=float, default=None, help="手动基线结束秒数")
    analyze_p.add_argument("--out", default=None, help="导出离线单文件 HTML 报告路径")
    analyze_p.add_argument("--json-out", default=None, help="导出 JSON 分析结果路径")
    analyze_p.add_argument("--no-asr", action="store_true", help="关闭本地 Whisper 语音转写")
    analyze_p.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL, help="Whisper 模型尺寸")
    analyze_p.add_argument("--language", default=None, help="语音语言提示，如 zh 或 en")

    return parser


def main(argv: list[str] | None = None) -> int:
    configure_tls()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        from veritas.api import create_app

        application = create_app(data_dir=args.data_dir)
        uvicorn.run(application, host=args.host, port=args.port)
        return 0

    if args.command == "analyze":
        video_path = Path(args.video)
        if not video_path.exists():
            print(f"错误：待测视频文件不存在：{video_path}", file=sys.stderr)
            return 2

        baseline_bundle = None
        if args.baseline:
            base_path = Path(args.baseline)
            if not base_path.exists():
                print(f"错误：独立基线视频文件不存在：{base_path}", file=sys.stderr)
                return 2
            print(f"[1/2] 正在提取独立平静基线视频特征：{base_path.name}")
            baseline_bundle = analyze_video_bundle(
                base_path,
                scene_preset=args.preset,
                face_policy=args.face_policy,
                enable_asr=not args.no_asr,
                whisper_model=args.whisper_model,
                language=args.language,
            )

        print(f"正在分析目标视频：{video_path.name}")
        main_bundle = analyze_video_bundle(
            video_path,
            scene_preset=args.preset,
            face_policy=args.face_policy,
            enable_asr=not args.no_asr,
            whisper_model=args.whisper_model,
            language=args.language,
            progress_cb=lambda pct, msg: print(f"  [{pct:3d}%] {msg}"),
        )

        mode: BaselineMode
        if baseline_bundle is not None:
            mode = "external_video"
        elif args.baseline_start is not None and args.baseline_end is not None:
            mode = "manual_segment"
        else:
            mode = "auto"

        scorer = DeceptionScorer()
        report = scorer.score(
            bundle=main_bundle,
            baseline_bundle=baseline_bundle,
            baseline_mode=mode,
            baseline_start=args.baseline_start,
            baseline_end=args.baseline_end,
            scene_preset=args.preset,
            title=video_path.name,
        )

        print("\n=== Veritas Cam 分析摘要 ===")
        print(f"样本名称：{report.title}")
        print(f"视频时长：{report.duration_sec:.1f}s | 场景预设：{report.scene_preset_label}")
        print(f"基线校准：{report.baseline.description}")
        print(f"综合偏离分：{report.overall_score:.1f} / 100（{report.risk_label}，峰值 {report.peak_score:.1f}）")
        for mod in report.modalities.values():
            state = f"{mod.score:.1f} 分（置信度 {mod.confidence * 100:.0f}%）" if mod.available else "已降级"
            print(f"  - {mod.name}: {state}")

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(render_html_report(report), encoding="utf-8")
            print(f"已导出离线 HTML 报告：{out_path}")

        if args.json_out:
            json_path = Path(args.json_out)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            print(f"已导出 JSON 数据：{json_path}")

        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
