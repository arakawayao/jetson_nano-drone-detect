# YOLOv8 无人机检测与跟踪：Jetson Xavier NX 板端推理

本项目在 **Jetson Xavier NX** 上运行 YOLOv8，使用 NVDEC 硬件解码、TensorRT FP16 推理、可见光与红外决策级融合和统一多目标跟踪。仓库名沿用 `jetson_nano-drone-detect`，下列数据均来自 Xavier NX，未在 Jetson Nano 上验证。

[板端报告 PDF](freeze_report/NX_Board_Report_v1.1.pdf) · [报告 Word](freeze_report/NX_Board_Report_v1.1.docx) · [课堂 PPTX（内嵌三机回放）](freeze_report/classroom/NX_YOLOv8_Class_v1.pptx) · [课件预览 PDF](freeze_report/classroom/NX_YOLOv8_Class_v1.pdf) · [检测质量明细 CSV](freeze_report/NX_Board_Quality_v1.1.csv)

![三机样片的板端轨迹与计时](freeze_report/metrics/annotated.jpg)

## 冻结版实测

| 板端任务 | 全段吞吐 | 稳定段吞吐 | 记录 |
| --- | ---: | ---: | --- |
| 可见光三机补帧视频，960×448 | 223.27 帧/秒 | 227.83 帧/秒 | [三轮计时](freeze_report/metrics/baseline.json) |
| 8 段可见光多机视频 | 172.41 帧/秒 | 224.34 帧/秒 | [汇总](freeze_report/metrics/summary.json) |
| 1080p 可见光单路 | 123.63 帧/秒 | 127.20 帧/秒 | [逐轮数据](freeze_report/metrics/results.json) |
| 同步可见光与红外单目标 | 84.18 对/秒 | 87.30 对/秒 | 每对执行两次检测、一次融合和轨迹更新 |

全段吞吐为总处理量除以总耗时，从打开本地视频前计到末帧跟踪完成，不含引擎加载、预热、绘框和保存。稳定段剔除各片开头 `min(100, 帧数 // 5)` 帧及其耗时。三机压测片由 UAVSwarm-48 的 30 FPS 原片补帧并往复播放生成，120 FPS 是播放帧率。[精度复核](freeze_report/metrics/quality.json)只计算首轮正向播放的 221 个原始标注时刻，换号 0 次。另用 8 段 JPEG 共 1,307 帧评估，精确率 68.66%，召回率 37.52%，密集小目标仍容易漏检。

## NX 本地运行

从仓库根目录运行。需要 Jetson 上的 CUDA、TensorRT 8.5、OpenCV 4、GStreamer 开发包和 NVIDIA 视频插件，以及 g++、pkg-config、Python 3。仓库只提供源码和精选测试记录，不含权重、TensorRT 引擎、原始数据集或开发板二进制。历史实验文档中 `runs/` 等路径指向原实验机上的本地文件。

`live/local_node.py` 从**仓库上一级目录**读取兼容本项目输出格式的 `mixed_fp16.engine` 和对应素材。三机样片为 `../videos/swarm48_120.mp4`（3,520 帧），单路与双光样片位于 `../videos/20190926_134054_1_1/`，文件名为 `visible_h264.mp4` 和 `infrared_h264.mp4`（各 1,000 帧）。`live/sample.json` 中的配准只适用于这组双光样片。

```bash
g++ -O3 -pthread -std=c++17 -mcpu=native -shared -fPIC -DNX_STREAM_NVDEC live/local_video.cpp \
  -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcudart -lnvinfer \
  $(pkg-config --cflags --libs opencv4 gstreamer-app-1.0 gstreamer-video-1.0) -o live/engine.so
python3 -B -u live/local_node.py hfr
python3 -B -u live/local_node.py visible
python3 -B -u live/local_node.py dual
```

每条命令单独运行三轮，输出 JSON 统计。核对 `status`、`nx_frames`、`full_fps` 和 `steady_fps`。需要统一双光 ID 时用 `live/local_node.py dual`；早期的 `run.py --mode dual` 只对两路独立跟踪。下方旧版实验命令中的目录、SSH 账号、链路本地地址均为原部署配置，迁移时需按实际环境调整。

## 双光决策级融合与 Windows 实时服务

打开 [实时演示](live/demo-nx.cmd) 或阅读 [运行、标定与验收说明](live/README.md)。实时服务单独构建，按帧对推流、统一目标 ID、在 NX 绘框并将结果发回 Windows。下文原有 `run.py` 和离线测速仍对应独立推理，不是融合服务的速度。

## 本轮优化版

**推荐先看 [实测报告](OPTIMIZATION.md)**。带 `--mapped` 的最终 720p 版本位于下方板端目录，三轮实测中位数为 208.902 FPS：

```bash
cd /home/zxn/nx_multimodal_03/opt_IMo4Y9hY/long_KOYTRIOE/mapped_zEwXeXVa
python3 -B run.py --mode visible --visible visible_5k.mp4 --single --mapped --engine mixed_fp16.engine
```

在 Windows 上重跑已部署环境的附加验证时，`long-nx.cmd` 复用首轮 `opt_IMo4Y9hY`，`mapped-nx.cmd` 复用第二轮 `long_KOYTRIOE`。这两个脚本绑定本次真实实验目录；重新部署后要先更新它们的路径。原版和每轮测量输出均保留。

Windows 的 `bench-nx.cmd` 经 SSH 在原工程内创建独立 `opt_XXXXXXXX` 目录，上传源码和测试脚本，保留原有 `nx_native`、引擎、视频和结果。重新执行将创建新实验并重新构建。只读输入通过相对路径复用；无需 sudo。`WORKSPACE=` 行给出实际实验路径。日志同时位于 Windows 的 `nx-bench-*.log` 和板端实验目录的 `board.log`。`benchmark.json` 为本轮汇总。

进入板端 **第二轮实验目录** 后，使用已生成的引擎，无需重建。当前板端的 `--tiles` 版本在下面的子目录，原来第一轮目录不包含这一选项。结果详见 `OPTIMIZATION.md`。

```bash
cd /home/zxn/nx_multimodal_03/opt_IMo4Y9hY/long_KOYTRIOE
python3 -B run.py --mode infrared --single --engine mixed_fp16.engine
python3 -B run.py --mode visible --multi --tiles --visible two_inputs.mp4 --engine mixed_fp16.engine
python3 -B run.py --mode dual --multi --engine mixed_fp16.engine
```

双目标合成片使用原始红外序列的两段画面；第二行只是借用单路视频入口，使用相同混合模型。真实多机验证时把 `two_inputs.mp4` 换成实拍输入。`--multi`（默认）保留经过 NMS 和跟踪关联的所有框，`--single` 仅保留最高分框。两路 ID 不互通。`--legacy-io` 恢复原先的 NV12 复制路径；省略 `--engine` 使用原 FP32 模型。运行原目录下的原程序可完全回退。

性能指标和复核方式：

- `fps` 含视频管道启动、逐帧解码、预处理、模型、跟踪、绘框、保存与编码收尾，不含模型加载、引擎构建和预热。单路主实验使用相同源和同一混合模型，对照旧程序 FP32 与新程序 FP16，三轮交替取中位数。不是分离变量的引擎微基准。
- `graph_ms` 为 CUDA 事件间的图执行时间，含 H2D、TensorRT 和 D2H。`gpu_wait_ms` 只是 CPU 完成其他工作后等待结果的时间。`read_submit_ms` 和 `read_submit_p95_ms` 是读帧开始至提交编码器的延迟，不含后续编码及显示。双缓冲时延迟与帧间隔不同。
- `--codec VIDEO jpeg` 在内存中对可见光前 24 帧以质量 95 编解码，单线程对三线程，校验 JPEG 字节及解码像素一致。测量图片批处理吞吐，不是单张延迟。`--codec VIDEO copy|wrap OUTPUT N` 对照 H.264 整条读写路径，两者都等 EOS；不是 JPEG 或单个硬件引擎指标。
- `test_tracking.cpp` 检查两目标调序、弱框、短时遮挡和旧轨迹过期。`multi_eval.py` 对红外源相差 40 帧的片段做左右拼接，按位置变换真值，以 IoU ≥ 0.5 一对一匹配。`both_matched` 只计两架同时匹配到不同轨迹的帧，`id_changes` 统计同一真值前后命中 ID 改变（包括跨漏检）。它不能代替真实多机交叉、互相遮挡和夜间测试。
- 历史 173.222 FPS 日志是 5000 帧、1280×720、416×256 输入、IoU 跟踪。当前目录中配对样本为各 1000 帧、两阶段 Kalman 跟踪。不能把两次实验的比值作为完全同条件的收益。

## 在已部署的开发板上运行

```bash
cd ~/nx_multimodal_03
python3 -B run.py --single
```

默认同时读取红外和可见光，使用混合训练的 YOLOv8n。两路按帧号同步，各自维护独立的跟踪 ID。--single 适用于每帧最多有一架无人机的样例，输出分数最高的一个框。多机画面去掉该参数。默认不限速，加入 --paced 可按文件时间戳回放。

| 任务 | 命令 |
|---|---|
| 单跑红外 | `python3 -B run.py --mode infrared --single` |
| 单跑可见光 | `python3 -B run.py --mode visible --single` |
| 分别用两套专用模型 | `python3 -B run.py --model specialists --single` |
| 输入自己的双路视频 | `python3 -B run.py --infrared /path/ir.mp4 --visible /path/rgb.mp4` |
| 只处理自己的可见光视频 | `python3 -B run.py --mode visible --visible /path/rgb.mp4` |

两路输入应为同步起始、帧率及帧数一致的恒定帧率 H.264 MP4。脚本会校验帧数、帧率、时间戳间隔。输入同一时刻是否对应同一场景仍取决于采集过程。每次运行创建新的 results 子目录，查看首行 OUTPUT 指示的路径。目录含带框 MP4、逐帧 CSV、运行日志及 summary.json。把结果目录传给 `bash combine.sh results/实际目录名` 可以在首次运行时生成并排视频。程序拒绝覆盖已存在的并排视频。

## 在同型号开发板上复现

以下是早期 FP32 实验记录，需要另备原工程包中的三份 ONNX 和 `get_pair.py`。板端实测环境为 L4T 35.6.4、TensorRT 8.5、CUDA、带 GStreamer 的 OpenCV 4、NVIDIA 视频插件、FFmpeg、Python 3、g++ 和 pkg-config。`setup.sh` 在目标板构建 FP32 引擎，不能替代上面的冻结版 FP16 引擎。

```bash
bash setup.sh
python3 -B get_pair.py
mkdir -p videos
cp -rn pairs/20190926_134054_1_1 videos/
bash convert.sh 20190926_134054_1_1
python3 -B run.py --single
```

下载步骤要求能访问公开的 [Anti-UAV 配对视频镜像](https://huggingface.co/datasets/CornBac0n/Anti-UAV-RGBT/tree/main/test/20190926_134054_1_1)。已有 pairs 子目录和原片时可跳过下载。视频从 MPEG-4 转为 H.264 以适配硬解码。当前实验板已备好视频和引擎，无需重复构建或转码。模型输出的是 3549 个网格上的四边距离和分数，须搭配本工程的解码器。

## 训练与复查

以下保留原训练环境的记录。训练、导出和历史复算脚本及其数据不随本次推理源码发布。

Windows 端在 Nvidia/nx_multimodal_03 运行。prepare.py 使用相邻 lab_delivery/data 中已转换的 Anti-UAV410 派生红外集和 DUT RGB 集。原始图像按最长边 416 等比缩放，按缩放后像素去重，优先保留测试集，其次验证集，最后训练集。原始文件保持不变。experiment.py 从上一级 yolov8n.pt 出发，三组均未继承旧小样本权重。

本机 Python 3.11 环境为 dl-pytorch。项目内 gpu 目录含 torch 2.5.1+cu121 和 torchvision 0.20.1+cu121，其他库来自已有 .deps（Ultralytics 8.3.235）。独立复现时可安装对应版本到新环境。使用 `python prepare.py` 准备数据，然后 `python experiment.py --series round2` 开始新实验。使用 `python export_nx.py --series round2 ir rgb mixed` 导出并检查坐标和置信度。不要混用不同实验的缓存或已生成的引擎。

在工程包解压目录执行 `python3 -B verify_results.py`，可从原始记录复算跟踪指标和处理速度。仅需 Python 标准库。README 中的训练命令另需上述数据、预训练权重及环境。
