# Cervical Cell Detection API (Go + ONNX Runtime)

A Go web service that runs a two-stage cervical cell pipeline on the CPU with **ONNX Runtime**. A fine-tuned **YOLOv8n** model finds every cell in a Pap smear image, then **DenseNet121** classifies each one as **normal** or **abnormal**, all in one batched call. Requests run concurrently on a pool of model sessions.

This is the serving side of my research *Optimized YOLOv8 + DenseNet Pipeline for Fast Cervical Cell Detection* (ICSEC 2025, IEEE Xplore), done at Universitas YARSI, Indonesia.

<p align="center">
  <img src="result.jpg" width="480" alt="Pap smear image with each detected cell boxed: green for normal, magenta for abnormal, each with its classifier probability">
</p>

## Research results

YOLOv8n (PyTorch) finds the cells and DenseNet121 (Keras/TensorFlow) classifies each one. Both were fine-tuned on the CRIC Pap smear dataset and exported to ONNX. On 40 test images, CPU only:

| Pipeline | Time |
|---|---|
| Naive (one classifier call per cell) | 60.03 s |
| Batched classification + single-class YOLOv8n | 14.93 s (4.0×) |
| ONNX Runtime + 8 CPU threads | **6.97 s (8.6×)** |

The bottleneck was per-cell call overhead, not compute. Every step is in the [research notebooks](https://github.com/dr-benny/cervical-cell-detection-research).

## How the service works

1. `POST /detect` or `/detect.json` receives an image (JPEG or PNG).
2. **Detect.** The image is resized to 640×640 and YOLOv8n outputs `1×5×8400` candidates. Boxes scoring under 0.25 are dropped and overlaps above 0.45 IoU are removed with non-max suppression.
3. **Classify.** Every box is cropped from the original image and resized to 90×90. All crops go to DenseNet121 as one `N×90×90×3` batch. The output is the probability that the cell is abnormal: above 0.5 is labeled abnormal (class 1), otherwise normal (class 0).
4. **Respond.** Return the image with boxes drawn on it, or the cells as JSON.

Resizing uses the same bilinear sampling as OpenCV's `cv2.resize`, so results match the Python research pipeline. On identical pixels (PNG input), every box matches and class probabilities differ by at most 0.03. With JPEG input the difference is a little larger, because Go's JPEG decoder produces slightly different pixels from OpenCV's.

### Concurrency

At startup the service loads a **pool of pipelines**, one per CPU core by default. Each holds its own YOLOv8n and DenseNet121 sessions with one ONNX Runtime thread. `net/http` serves each request on its own goroutine. That goroutine takes a free pipeline from a buffered channel, runs it and puts it back, so several images are processed at once and no global lock is needed. This mirrors the session pool and thread pool from the research notebooks.

## Performance

Measured on an Intel Core i5-10300H (4 cores, 8 threads), CPU only.

**Batch benchmark.** All 100 images in the CRIC test split, 3,427 cells detected and classified, run with `go run . -bench <folder>`:

| Setup | Total | Per image |
|---|---|---|
| 1 pipeline, 8 ORT threads | 39.14 s | 0.391 s |
| **8 pipelines, 1 ORT thread each** | **17.70 s** | **0.177 s** |

**Load test.** [Locust](locustfile.py), 16 users, 60 s, with Locust running on the same machine:

| Setup | Requests/s | Median latency | p95 | Failures |
|---|---|---|---|---|
| 1 pipeline, 8 ORT threads | 2.96 | 4.4 s | – | 0 |
| **8-pipeline pool** | **7.48** | **1.1 s** | **1.5 s** | **0** |

## Run it

Needs Go 1.25+ on Linux x64. The ONNX Runtime 1.23.2 shared library is included in `onnxruntime-linux-x64-1.23.2/`.

```bash
go run .
# Loaded 8 pipelines (YOLOv8n + DenseNet121, 1 ORT thread each). Listening on :8080
```

Open http://localhost:8080 to use the web page, or call the API:

```bash
curl -F image=@samples/<image>.jpg http://localhost:8080/detect -o result.jpg
curl -F image=@samples/<image>.jpg http://localhost:8080/detect.json
```

```json
{"width":640,"height":640,"cells":[{"box":[570.1,567.2,613.9,626.0],"confidence":0.836,"class":0,"label":"normal","class_prob":0.001}, ...]}
```

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8080` | HTTP port |
| `POOL_SIZE` | number of CPUs | Pipelines that run at the same time |
| `ORT_THREADS` | `1` | ONNX Runtime threads per session |
| `ORT_LIB_PATH` | bundled `libonnxruntime.so` | ONNX Runtime library path |

### Benchmark and load test

```bash
go run . -bench samples/                 # time the pipeline on a folder

pip install locust
locust -f locustfile.py --host http://localhost:8080 --headless -u 16 -r 4 -t 60s
```

## Project layout

| File | Purpose |
|---|---|
| `main.go` | HTTP server and `/detect`, `/detect.json` handlers |
| `model.go` | ONNX Runtime sessions, OpenCV-style resizing, batched classification, pipeline pool |
| `postprocess.go` | Decode YOLO output, confidence filter, NMS |
| `visualize.go` | Draw class-colored boxes, encode JPEG |
| `bench.go` | `-bench` mode: concurrent run over a folder |
| `locustfile.py` | Load test |
| `model.onnx` | Fine-tuned YOLOv8n cell detector |
| `densenet121_cric.onnx` | Fine-tuned DenseNet121 cell classifier |
| `samples/` | Five test images from the dataset |

## Dataset

Sample images come from the [CRIC-based Roboflow dataset](https://universe.roboflow.com/viume/my-first-project-qyizm), licensed CC BY 4.0.

## Stack

Go · ONNX Runtime ([onnxruntime_go](https://github.com/yalue/onnxruntime_go)) · YOLOv8 (PyTorch) · DenseNet121 (Keras/TensorFlow) · Locust
