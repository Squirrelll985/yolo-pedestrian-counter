"""
基于 YOLO 的行人检测与人数统计。
支持图片、视频文件；对 COCO「person」类别（索引 0）进行检测与计数。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# COCO 数据集中 person 的类别 id
PERSON_CLASS_ID = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO 行人检测与计数")
    p.add_argument(
        "source",
        type=str,
        help="输入：图片或视频路径",
    )
    p.add_argument(
        "-o",
        "--output",
        type=str,
        default="",
        help="输出路径（视频写 mp4/avi；图片写 png/jpg）。不填则仅弹窗预览",
    )
    p.add_argument(
        "-m",
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLO 权重，如 yolov8n.pt、yolov8s.pt（首次运行自动下载）",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="置信度阈值",
    )
    p.add_argument(
        "--device",
        type=str,
        default="",
        help="设备：cuda、cpu 或 0,1,...；默认自动",
    )
    return p.parse_args()


def load_model(model_path: str, device: str):
    from ultralytics import YOLO

    model = YOLO(model_path)
    if device:
        model.to(device)
    return model


def count_persons_in_result(result) -> int:
    """从 ultralytics Results 中统计 person 数量。"""
    if result.boxes is None or len(result.boxes) == 0:
        return 0
    cls = result.boxes.cls.cpu().numpy().astype(int)
    return int(np.sum(cls == PERSON_CLASS_ID))


def draw_overlay(frame: np.ndarray, result, count: int) -> np.ndarray:
    """绘制人数和检测框，密集画面把文字留给汇总。"""
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    label = f"PERSON  {count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(.38, min(w, h) / 1000)
    thickness = max(1, round(scale * 2))
    accent, ink = (212, 247, 130), (42, 34, 21)
    boxes = result.boxes
    if boxes is not None:
        positions = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()
        for (x1, y1, x2, y2), confidence, class_id in zip(positions, confidences, classes):
            if int(class_id) != PERSON_CLASS_ID:
                continue
            x1, x2 = (max(0, min(w - 1, round(x))) for x in (x1, x2))
            y1, y2 = (max(0, min(h - 1, round(y))) for y in (y1, y2))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), ink, thickness + 2, cv2.LINE_AA)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), accent, thickness, cv2.LINE_AA)
            if count <= 8:
                tag = f"{confidence:.2f}"
                (tag_width, tag_height), _ = cv2.getTextSize(tag, font, scale * .55, 1)
                if x2 - x1 >= tag_width + 9 and y1 >= tag_height + 8:
                    cv2.rectangle(annotated, (x1, y1 - tag_height - 8), (x1 + tag_width + 8, y1), ink, -1)
                    cv2.putText(annotated, tag, (x1 + 4, y1 - 4), font, scale * .55, accent, 1, cv2.LINE_AA)
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    pad = max(6, round(scale * 13))
    cv2.rectangle(annotated, (pad, pad), (tw + pad * 3, th + baseline + pad * 3), ink, -1)
    cv2.putText(annotated, label, (pad * 2, th + pad * 2), font, scale, accent, thickness, cv2.LINE_AA)
    return annotated


def is_video_path(path: Path) -> bool:
    suffix = path.suffix.lower()
    return suffix in {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v", ".flv"}


def infer_image(model, path: Path, conf: float) -> tuple[np.ndarray, int]:
    """对单张图片推理，返回 BGR 可视化图与行人数。"""
    results = model.predict(
        source=str(path),
        conf=conf,
        classes=[PERSON_CLASS_ID],
        verbose=False,
    )
    result = results[0]
    count = count_persons_in_result(result)
    frame = result.orig_img
    if frame is None:
        frame = cv2.imread(str(path))
    vis = draw_overlay(frame, result, count)
    return vis, count


def infer_video(
    model, path: Path, conf: float, output: Path
) -> tuple[int, int, int]:
    """
    对视频逐帧推理并写入 output。
    返回 (总帧数, 所有帧中行人数量最大值, 最后一帧行人数)。
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, fps, (w, h))

    frame_idx = 0
    max_count = 0
    last_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = model.predict(
                source=frame,
                conf=conf,
                classes=[PERSON_CLASS_ID],
                verbose=False,
            )
            result = results[0]
            count = count_persons_in_result(result)
            vis = draw_overlay(frame, result, count)
            frame_idx += 1
            max_count = max(max_count, count)
            last_count = count
            if frame_idx % max(1, int(fps)) == 1 or frame_idx <= 1:
                print(f"帧 {frame_idx}: 行人数 = {count}")
            writer.write(vis)
    finally:
        cap.release()
        writer.release()

    return frame_idx, max_count, last_count


def run_image(model, path: Path, conf: float, output: Path | None) -> None:
    vis, count = infer_image(model, path, conf)
    print(f"检测到行人数: {count}")

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), vis)
        print(f"已保存: {output}")
    else:
        cv2.imshow("YOLO Pedestrian", vis)
        print("按任意键关闭窗口")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video(model, path: Path, conf: float, output: Path | None) -> None:
    if output is None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"无法打开视频: {path}", file=sys.stderr)
            sys.exit(1)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                results = model.predict(
                    source=frame,
                    conf=conf,
                    classes=[PERSON_CLASS_ID],
                    verbose=False,
                )
                result = results[0]
                count = count_persons_in_result(result)
                vis = draw_overlay(frame, result, count)
                frame_idx += 1
                if frame_idx % max(1, int(fps)) == 1 or frame_idx <= 1:
                    print(f"帧 {frame_idx}: 行人数 = {count}")
                cv2.imshow("YOLO Pedestrian (q退出)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
        return

    infer_video(model, path, conf, output)
    print(f"已保存视频: {output}")


def main() -> None:
    args = parse_args()
    path = Path(args.source).expanduser().resolve()
    if not path.is_file():
        print(f"文件不存在: {path}", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.output).expanduser().resolve() if args.output else None

    model = load_model(args.model, args.device)

    if is_video_path(path):
        run_video(model, path, args.conf, out_path)
    else:
        run_image(model, path, args.conf, out_path)


if __name__ == "__main__":
    main()
