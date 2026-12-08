# YOLOv8 行人检测与人数统计

使用 YOLOv8 在图片或视频中定位行人。网页并排显示原图和检测结果，视频可导出。

## 本地运行

`python -m pip install -r requirements.txt` 后执行 `python app.py`，打开 `http://127.0.0.1:7860`。第一次选择模型时由依赖下载权重。

## 教学练习

对同一张图使用两个置信度阈值，比较目标框和单帧人数。

## 界面与实验图

**新工作台的原图与推理结果**

![新工作台的原图与推理结果](docs/preview-01.webp)

**手机尺寸的行人检测工作台**

![手机尺寸的行人检测工作台](docs/preview-02.webp)

**俯拍斑马线行人识别**

![俯拍斑马线行人识别](docs/preview-03.webp)

**上传照片与人数统计**

![上传照片与人数统计](docs/preview-04.webp)

**密集路口 · 阈值 0.25**

![密集路口 · 阈值 0.25](docs/preview-05.webp)

**同一街口 · 阈值 0.55**

![同一街口 · 阈值 0.55](docs/preview-06.webp)

### 样片来源

- [Gioele Gatto / Pexels](https://www.pexels.com/photo/high-angle-view-of-people-crossing-the-street-on-the-crosswalk-19882773/)
- [Darya Sannikova / Pexels](https://www.pexels.com/photo/crowd-of-people-strolling-on-crosswalk-in-city-district-3824722/)
- [Faruk Tokluoğlu / Pexels](https://www.pexels.com/photo/people-standing-near-crosswalk-in-city-7385401/)
- [Jun Jie Yam / Wikimedia Commons（截帧并加标注）](https://commons.wikimedia.org/wiki/File:Scramble_Crossing_at_Robinson_Road_in_Singapore_-_September_2022.webm)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
