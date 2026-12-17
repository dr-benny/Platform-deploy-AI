# Cervical Cell Detection API (Go + ONNX Runtime)

A Go web service that runs a fine-tuned **YOLOv8n** cell detector through **ONNX Runtime** on the CPU. Upload a Pap smear image and get it back with every detected cell boxed and scored.

This is the serving side of my research *Optimized YOLOv8 + DenseNet Pipeline for Fast Cervical Cell Detection* (ICSEC 2025, IEEE Xplore), done at Universitas YARSI, Indonesia.

<p align="center">
  <img src="result.jpg" width="480" alt="Pap smear image with detected cells boxed in red and labeled with confidence scores">
</p>

## Research results

The full pipeline uses YOLOv8n to find cells and DenseNet121 to classify each one, both fine-tuned in PyTorch on the CRIC Pap smear dataset. On 40 test images, CPU only:

| Pipeline | Time |
|---|---|
| Naive (one classifier call per cell) | 60.03 s |
| Batched classification | 14.93 s (4.0×) |
| ONNX Runtime + 8 CPU threads | **6.97 s (8.6×)** |

The bottleneck was per-cell call overhead, not compute. The optimized two-stage pipeline ends up faster than single-stage YOLOv8n.

## How the service works

1. `POST /detect` receives an image (JPEG or PNG).
2. The image is resized to 640×640 and turned into a normalized `1×3×640×640` tensor (`model.go`).
3. ONNX Runtime runs `model.onnx`, which outputs `1×5×8400` (box + confidence).
4. Boxes under 0.5 confidence are dropped, and overlaps above 0.7 IoU are removed with non-max suppression (`postprocess.go`).
5. The boxes are drawn onto the original image and sent back as a JPEG (`visualize.go`).

The model loads once at startup, and one session is shared across requests behind a mutex.

## Run it

Needs Go 1.25+ on Linux x64. The ONNX Runtime 1.23.2 shared library is included in `onnxruntime-linux-x64-1.23.2/`.

```bash
go run .
# Model loaded. Starting server on :8080...
```

Open http://localhost:8080 to use the web page, or call the API directly:

```bash
curl -F image=@cells.jpg http://localhost:8080/detect -o result.jpg
```

## Project layout

| File | Purpose |
|---|---|
| `main.go` | HTTP server, `/detect` handler, static web page |
| `model.go` | ONNX Runtime session and image → tensor preprocessing |
| `postprocess.go` | Decode YOLO output, confidence filter, NMS |
| `visualize.go` | Draw boxes and labels, encode JPEG |
| `public/index.html` | Upload page |
| `model.onnx` | Fine-tuned YOLOv8n cell detector |

## Stack

Go · ONNX Runtime ([onnxruntime_go](https://github.com/yalue/onnxruntime_go)) · YOLOv8 · PyTorch · DenseNet121
