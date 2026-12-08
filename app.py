"""
网页端：上传图片或视频，YOLO 行人检测与计数，预览并下载结果。
运行: python app.py
浏览器打开提示的地址（默认 http://127.0.0.1:7860）
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import gradio as gr

from pedestrian_counter import infer_image, infer_video, is_video_path, load_model

_model = None
_model_key: tuple[str, str] | None = None

WORKSPACE_CSS = """
.gradio-container {background:#f1f5f9 !important; color:#183048 !important}
#workspace {max-width:1320px; margin:0 auto; padding:24px clamp(12px,3vw,36px) 42px}
#vision-heading {background:#152b40; color:white; padding:22px 26px; border-radius:11px}
#vision-heading h1, #vision-heading p {color:white; margin:0}
#vision-heading h1 {font-size:clamp(22px,3vw,33px); margin:7px 0}
#vision-heading p:first-child {color:#b4d8ee; font-size:13px}
#vision-form, #vision-results {padding:16px; border:1px solid #ccdbe6; border-radius:10px; background:white}
#vision-run {background:#175b83; border-color:#175b83; color:white}
#vision-previews {gap:10px}
#vision-summary {padding:8px 0; min-height:100px}
@media (max-width: 720px) {#workspace {padding:12px 10px} #vision-heading {padding:17px}}
"""


def get_model(model_name: str, device: str) -> object:
    global _model, _model_key
    dev = device.strip() if device else ""
    key = (model_name, dev)
    if _model is None or _model_key != key:
        _model = load_model(model_name, dev)
        _model_key = key
    return _model


def process_file(
    file_path: str | None,
    conf: float,
    model_name: str,
    device: str,
):
    if not file_path:
        return None, None, "请先上传图片或视频文件。"

    path = Path(file_path)
    if not path.is_file():
        return None, None, f"无效文件路径: {path}"

    try:
        model = get_model(model_name, device)
    except Exception as e:
        return None, None, f"加载模型失败: {e}"

    conf = float(conf)
    if conf < 0.05 or conf > 0.95:
        return None, None, "置信度建议在 0.05～0.95 之间。"

    try:
        if is_video_path(path):
            fd, out_name = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            out = Path(out_name)
            frames, max_c, last_c = infer_video(model, path, conf, out)
            if frames == 0:
                out.unlink(missing_ok=True)
                return None, None, "视频无法解码或未包含有效帧。"
            text = (
                f"**处理完成**（YOLO 行人检测）\n\n"
                f"- 总帧数：**{frames}**\n"
                f"- 单帧人数峰值：**{max_c}**\n"
                f"- 最后一帧人数：**{last_c}**\n\n"
                f"下方可播放标注后的视频，并可下载保存。"
            )
            return None, str(out), text

        vis_bgr, count = infer_image(model, path, conf)
        rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        text = (
            f"**检测完成**\n\n"
            f"当前画面中检测到 **{count}** 位行人（person 类别）。\n\n"
            f"结果图如下，可右键另存或截图保存。"
        )
        return rgb, None, text
    except Exception as e:
        return None, None, f"处理出错: {e}"


def preview_image(file_path: str | None) -> str | None:
    path = Path(file_path) if file_path else None
    return str(path) if path and path.is_file() and not is_video_path(path) else None


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="行人检测与人数统计", css=WORKSPACE_CSS, theme=gr.themes.Soft()) as demo:
        with gr.Column(elem_id="workspace"):
            gr.Markdown(
                "YOLOv8 / person\n\n"
                "# 行人检测与人数统计\n\n"
                "图片查看当帧人数，视频查看总帧数、单帧峰值及标注文件。",
                elem_id="vision-heading",
            )
            with gr.Row():
                with gr.Column(scale=3, min_width=240, elem_id="vision-form"):
                    file_in = gr.File(
                        label="上传图片或视频",
                        file_types=[".jpg", ".jpeg", ".png", ".bmp", ".webp", ".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"],
                        type="filepath",
                    )
                    model_dd = gr.Dropdown(
                        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
                        value="yolov8n.pt",
                        label="模型权重",
                        info="首次运行会下载所选权重。",
                    )
                    conf_sl = gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="置信度阈值")
                    with gr.Accordion("推理设备", open=False):
                        device_in = gr.Textbox(label="设备", placeholder="留空自动，或输入 cpu / cuda", lines=1)
                    run_btn = gr.Button("开始检测", variant="primary", elem_id="vision-run")
                    stat_md = gr.Markdown("选择样本后开始检测。", elem_id="vision-summary")
                with gr.Column(scale=8, min_width=300, elem_id="vision-results"):
                    with gr.Tab("图片对照"):
                        with gr.Row(elem_id="vision-previews"):
                            original = gr.Image(label="输入原图", type="filepath", interactive=False, height=390)
                            img_out = gr.Image(label="检测结果", type="numpy", interactive=False, height=390)
                    with gr.Tab("标注视频"):
                        vid_out = gr.Video(label="视频结果", interactive=False)

            file_in.change(preview_image, inputs=file_in, outputs=original, queue=False)
            run_btn.click(
                fn=process_file,
                inputs=[file_in, conf_sl, model_dd, device_in],
                outputs=[img_out, vid_out, stat_md],
            )

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="127.0.0.1", server_port=7860, share=False)
