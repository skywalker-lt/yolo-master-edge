<h1 align="center">YOLO-Master Edge</h1>

<p align="center">
  <em>Cross-platform edge inference runtime for frontier vision intelligence</em>
</p>

<p align="center">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-yolomaster--api-2496ED.svg?logo=docker&logoColor=white">
  <img alt="C++" src="https://img.shields.io/badge/C++-17-blue.svg?style=flat&logo=c%2B%2B">
  <img alt="Onnx-runtime" src="https://img.shields.io/badge/OnnxRuntime-717272.svg?logo=Onnx&logoColor=white">
  <img alt="NCNN" src="https://img.shields.io/badge/NCNN-Tencent-blue.svg">
  <img alt="MNN" src="https://img.shields.io/badge/MNN-Alibaba-orange.svg">
  <img alt="TensorRT" src="https://img.shields.io/badge/TensorRT-NVIDIA-76B900.svg">
  <img alt="Core ML" src="https://img.shields.io/badge/CoreML-Apple-black.svg">
  <br>
  <img alt="Linux" src="https://img.shields.io/badge/Linux-FCC624.svg?logo=linux&logoColor=black">
  <img alt="Windows" src="https://img.shields.io/badge/Windows-0078D6.svg?logo=windows&logoColor=white">
  <img alt="Jetson" src="https://img.shields.io/badge/Jetson%20Orin-76B900.svg?logo=nvidia&logoColor=white">
  <img alt="macOS" src="https://img.shields.io/badge/macOS-000000.svg?logo=apple&logoColor=white">
  <img alt="iOS" src="https://img.shields.io/badge/iOS-000000.svg?logo=apple&logoColor=white">
  <img alt="Android" src="https://img.shields.io/badge/Android-3DDC84.svg?logo=android&logoColor=white">
</p>

This project provides a universal inference runtime for [YOLO-Master](https://github.com/Tencent/YOLO-Master) and many other modern real-time object-detection (RTOD) frameworks, leveraging, [ONNX Runtime](https://onnxruntime.ai/), [NCNN](https://github.com/Tencent/ncnn), [MNN](https://github.com/alibaba/mnn), [TensorRT](https://github.com/nvidia/tensorrt), and [CoreML](https://github.com/apple/coremltools) backends. It runs on almost every platform: Linux, Windows (10/11), Jetson, MacOS, **iOS ([Download directly](https://apps.apple.com/app/yolo-master-edge/id6805494583) on App Store)**, and **Android (NEW!)**; supports CPU, [CUDA](https://developer.nvidia.com/cuda-toolkit), [MPS](https://developer.apple.com/documentation/metalperformanceshaders), and NPU (on Android and Apple devices). It's capable of auto-detecting the model format, class names, and input size -- designed for real-time, end-to-end edge deployment in some of the most challenging tasks (VisDrone, SKU-110K, AI-TOD-v2, etc.).

<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skywalker-lt/yolo-master-edge/main/assets/edge_deployment_architecture_dark.png">
    <img src="https://raw.githubusercontent.com/skywalker-lt/yolo-master-edge/main/assets/edge_deployment_architecture_light.png" width="900" alt="Edge Deployment Bundle, Architecture">
  </picture>
</p>

---

## 🚀 Updates (Latest First)
- **2026-12-02 · 🎉 iOS v1.2.1 on the App Store 📲:** YOLO-Master Edge for iPhone and iPad is available worldwide ([**App Store**](https://apps.apple.com/app/yolo-master-edge/id6805494583)). This version adds whole-body pose estimation, 7 bundled Core ML models, model performance and thermal benchmark, and Live and Photo modes. Fully on-device, free, no telemetry. The first official Android build is expected in mid-January 2027.
- **2026-10-01 · v1.2.0 for Linux and macOS:** Linux backend split: six prebuilt Linux bundles (ncnn, MNN, ONNX CPU, ONNX CUDA 12, TensorRT 10, all-in-one) and a rebuilt macOS app with Inference and Bench modes. New in all runtime backends: `--bench` mode with a shared JSON schema, in-process mAP scoring (`--accuracy`), BoT-SORT / ByteTrack tracking, and GPU preprocessing on CUDA and Metal. Also adds Neural Engine export and API server 1.2.1. [Release notes](https://github.com/skywalker-lt/yolo-master-edge/releases/tag/v1.2.0)
- **2026-09-11 · API Server v1.2.0:** `yolomaster_server` exposes the runtime as a REST + WebSocket inference service on ONNX Runtime (CPU/CUDA), TensorRT, ncnn or MNN, with Prometheus metrics, a Python client and a [Docker image](https://hub.docker.com/r/skywalker0501/yolomaster-api). Docs: [`docs/API.md`](docs/API.md)
- **2026-09-11 · Android v1.1.0-alpha:** YOLO-Master Edge is on its 6th platform, a native Kotlin / Jetpack Compose port of the iOS app with two runtimes: ncnn (CPU or Vulkan GPU) and ONNX Runtime + Qualcomm QNN on the Hexagon NPU (9 to 20 ms per frame on a Galaxy S26). Sideload only for now. 
- **2026-08-27 · iOS v1.1.0 beta:** The 5th platform of YOLO-Master Edge, a native SwiftUI app on Core ML with Live, Photo, Bench and Settings modes, distributed through [TestFlight](https://testflight.apple.com/join/EVExpVHD) (expired, check the latest App Store GA versino). Up to 51 FPS end-to-end on an iPhone 17 Pro Max. 
- **2026-08-12 · v1.1.0 on all platforms:** Sparse SAHI sliced inference, CW-NMS, annotation export (YOLO TXT / COCO JSON / Pascal VOC XML), and zoom and pan for GUI apps. First prebuilt Linux x86_64 bundles and a Jetson Orin bundle with the full feature set. [Release notes](https://github.com/skywalker-lt/yolo-master-edge/releases/tag/v1.1.0)
- **2026-07-27 · Windows GUI App (ONNX, ncnn, MNN) v1.0.0:** A Dear ImGui frontend for Windows 10/11 that ships ONNX Runtime, ncnn and MNN in a single executable, with GPU acceleration for up to a 4x speedup. [Release notes](https://github.com/skywalker-lt/yolo-master-edge/releases/tag/v1.0.0-windows)
- **2026-07-17 · macOS GUI App (Core ML) v1.0.0:** A native SwiftUI app for detection and segmentation on images, folders, video and live webcam, with real-time conf / IoU tuning. Universal, signed and notarized, for macOS 14+. [Release notes](https://github.com/skywalker-lt/yolo-master-edge/releases/tag/v1.0.0-macos)
---

## ✨ Benefits

- **Universal CLI Binary for Linux and Windows:** A single executable integrates **ONNX Runtime**, **NCNN** and **MNN** backends; the backend, class names, and input size are auto-detected from the model, no recompilation or any dataset YAML needed at runtime.
- **Verified Accuracy:** Reproduces the PyTorch original to **< 0.5%** mAP50-95 across ONNX / NCNN / MNN, and **< 1.0%** under INT8 quantization, on 548 VisDrone validation images.
- **Deployment-Friendly:** Cross-platform [CMake](https://cmake.org/) build producing **self-contained and relocatable bundles** for Linux x86_64 and Windows 10/11, installable by unzip, no dependencies on the target.
- **GUI:** On Windows 10/11 and MacOS, there are user-friendly GUI runners which integarates all functions of the CLI bundles and supports GPU acceleration.
- **GPU Acceleration:** Supports FP32 CPU inference & [NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit) GPU acceleration through the ONNX Runtime CUDA Execution Provider on both Linux and Windows, on Windows via NCNN's [Vulkan](https://vulkan.org) & MNN's [OpenCL](https://opencl.org), on [NVIDIA Jetson](https://developer.nvidia.com/embedded-computing) Orin via a native TensorRT backend (JetPack 7), and accelerated on MacOS via [MPS](https://developer.apple.com/documentation/metalperformanceshaders) beind Core ML.

## ☕ Note

The exported models embed their class names, input size, and stride as ONNX/NCNN/MNN metadata, so the runtime configures itself from the model file. Post-processing is tuned for the vertical domain, aspect-ratio-preserving letterbox, per-class **multi-label** NMS, and a low default confidence threshold appropriate for VisDrone's small, dense objects.

## 📦 Exporting Models

Pre-built models (trained on VisDrone) are attached to the [Releases](https://github.com/skywalker-lt/yolo-master-edge/releases) page. To export your own trained [YOLO-Master](https://github.com/Tencent/YOLO-Master) checkpoint, use the Ultralytics `export` mode.

### ONNX

```python
from ultralytics import YOLO

# Load a trained YOLO-Master-EsMoE-N checkpoint
model = YOLO("EsMoE-N_VisDrone.pt")

# opset=12 for broad compatibility (ORT + NCNN + MNN)
# simplify=True runs onnxsim; dynamic=False fixes the input shape for C++ deployment
model.export(format="onnx", opset=12, simplify=True, dynamic=False, imgsz=640)
```

### NCNN (via pnnx) and MNN

```bash
# NCNN: Ultralytics uses pnnx under the hood
yolo export model=EsMoE-N_VisDrone.pt format=ncnn imgsz=640

# MNN: convert the exported ONNX with MNN's converter
mnnconvert -f ONNX --modelFile esmoe_n_visdrone_sim.onnx --MNNModel esmoe_n_visdrone.mnn --bizCode edge
```

For more details on exporting, refer to the [Ultralytics Export documentation](https://docs.ultralytics.com/modes/export/).

### Core ML

```zsh
# detector or segmenter (task auto-detected)
python coreml_export/export_coreml.py --weights model.pt --imgsz 640 --out model.mlpackage

# YOLO-Master default imgsz is 800 for AI-TOD models: pass --imgsz accordingly
python coreml_export/export_coreml.py --weights yolo-master-v0.1-N_aitodv2.pt --imgsz 800 --out v0.1-N.mlpackage

# sunsmarterjie/yolov12 checkpoints (split qk+v area-attention): stock ultralytics + the flag
python coreml_export/export_coreml.py --weights yolov12x.pt --imgsz 640 --out yolov12x.mlpackage --yolov12-aattn

# a LoRA fine-tune: merge the trained adapters first
python coreml_export/export_coreml.py --weights base.pt --merge-lora-dir lora_adapter/ --imgsz 640 --out ft.mlpackage
```


## ⚙️ Dependencies

Ensure you have the following dependencies installed （not required if you only want to smoke-test the pre-built bundles):

### Linux & Windows

| Dependency                                                          | Version       | Notes                                                                                                          |
| :------------------------------------------------------------------ | :------------ | :------------------------------------------------------------------------------------------------------------- |
| [ONNX Runtime](https://onnxruntime.ai/docs/install/)                | >=1.18        | Download pre-built binaries or build from source. Use the GPU build for the CUDA Execution Provider.           |
| [NCNN](https://github.com/Tencent/ncnn/releases)                    | recent        | Tencent NCNN; on Windows use the `windows-vs2022` prebuilt.                                                     |
| [OpenCV](https://opencv.org/releases/)                              | >=4.5.0       | Used for image preprocessing (`core` + `imgproc`).                                                             |
| C++ Compiler                                                        | C++17 Support | Needed for `<filesystem>`. ([GCC](https://gcc.gnu.org/), [Clang](https://clang.llvm.org/), MSVC 2022/2026)      |
| [CMake](https://cmake.org/download/)                                | >=3.16        | Cross-platform build system generator.                                                                         |
| [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) (Optional)| 12.x          | Required for GPU acceleration via ONNX Runtime's CUDA Execution Provider (match your ONNX Runtime GPU build).   |
| [MNN](https://github.com/alibaba/MNN) (Optional)                    | >=3.0         | Only for the third export format / benchmarking.                                                               |

> **Note:** The CUDA Execution Provider is ABI-coupled to a CUDA major version, use the ONNX Runtime GPU build that matches your CUDA Toolkit (e.g. the CUDA-12 build with CUDA 12.x), or you'll hit loader errors.


### MacOS
|                                                         | Version       | Notes                                                                                                          |
| :------------------------------------------------------------------ | :------------ | :------------------------------------------------------------------------------------------------------------- |
| MacOS | Sonoma or newer (14.0+) | SwiftUI API floor (onKeyPress, zero-param onChange)  |
| [Xcode Command Line Tools](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools/) | Xcode 15+    | Install with xcode-select --install. Provides swift, codesign, ditto. Full Xcode GUI not required for a build.   |
| [Swift toolchain](https://www.swift.org/swiftly/documentation/swiftly/install-toolchains/) | 5.9+  | swift-tools-version:5.9 in Package.swift; ships with the CLT/Xcode above. Build: swift build -c release --package-path mac. |       
| Apple SDK frameworks | macOS 14+ SDK (system) | SwiftUI, AppKit, AVFoundation, Core ML, Core Image, Core Video, ImageIO, QuartzCore, etc. |


## 🛠️ Build Instructions

### CLI (Linux & Windows)

1.  **Clone the Repository:**

    ```bash
    git clone https://github.com/skywalker-lt/yolo-master-edge.git
    cd yolo-master-edge/cpp
    ```

2.  **Create Build Directory:**

    ```bash
    mkdir build && cd build
    ```

3.  **Configure with CMake:**
    Point CMake at your extracted ONNX Runtime and NCNN SDKs via `ONNXRUNTIME_ROOT` and `NCNN_ROOT`.

    ```bash
    # Example for Linux (adjust paths as needed)
    cmake .. -DCMAKE_BUILD_TYPE=Release \
      -DONNXRUNTIME_ROOT=/path/to/onnxruntime \
      -DNCNN_ROOT=/path/to/ncnn
    ```

    ```bat
    :: Example for Windows, from the "x64 Native Tools Command Prompt"
    cmake .. -DCMAKE_BUILD_TYPE=Release ^
      -DOpenCV_DIR=C:/dev/opencv/build/x64/vc16/lib ^
      -DONNXRUNTIME_ROOT=C:/dev/onnxruntime-win-x64 ^
      -DNCNN_ROOT=C:/dev/ncnn-windows-vs2022/x64
    ```

    **CMake Options:**
    - `-DONNXRUNTIME_ROOT=<path>`: **(Required)** Path to the extracted ONNX Runtime library.
    - `-DNCNN_ROOT=<path>`: **(Required)** Path to the extracted NCNN library.
    - `-DCMAKE_BUILD_TYPE=Release`: (Optional) Build with optimizations.
    - `-DPORTABLE=ON`: (Optional, Linux) Slim build for a small self-contained bundle (image inference only).
    - If CMake struggles to find OpenCV, set `-DOpenCV_DIR=/path/to/opencv/build`.

4.  **Build the Project:**
    Use the build tool generated by CMake (Make, Ninja, or Visual Studio).

    ```bash
    # Using CMake's generic build command (works with Make, Ninja, MSBuild)
    cmake --build . --config Release
    ```

5.  **Locate Executable:**
    The compiled executable (`yolomaster_edge`, or `yolomaster_edge.exe` on Windows) is located in the `build` directory. On Windows the required backend and OpenCV DLLs are auto-copied next to it.

### Windows GUI (with CUDA)

1. **Clone the Repository**
   ```shell
   git clone https://github.com/skywalker-lt/yolo-master-edge.git
   cd yolo-master-edge/gui
   ```
   
2. **Copy and Edit the Paths**
   ```bat
   copy sdk-paths.example.cmd sdk-paths.cmd
   ```
   Edit `sdk-paths.cmd` with your locations. It is gitignored. Leave a backend blank to skip it.
   
4. **Build**
   ```bat
   build.cmd            :: configure + build Release
   build.cmd run        :: build, then launch
   build.cmd clean      :: wipe build\ first
   ```
   Output: `gui\build\Release\yolomaster_gui.exe`

   > If PowerShell blocks `.ps1` scripts, use `.cmd` scripts as they are not subject to execution policy. `build.ps1` is equivalent and takes the same paths as parameters.   
   
### MacOS 

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/skywalker-lt/yolo-master-edge.git
    cd yolo-master-edge/cpp
    ```

2.  **Build the App and Run** 
    ```zsh
    xcode-select --install
    swift run -c release --package-path mac YOLOMasterApp
    ```

## 🚀 Usage (CLI)

Run the executable, pointing it at a model and a source (image, directory, video, or `dataset.yaml`):

```bash
./yolomaster_edge --model ../../models/esmoe_n_visdrone_sim.onnx \
                  --source path/to/image_or_dir \
                  --conf 0.25 --out out
```

The backend is inferred from the model (`.onnx` → ONNX Runtime, an NCNN directory → NCNN), and class names and input size are read from the model metadata. Common options:

```text
--backend      auto | onnx | ncnn        (default: auto-detect)
--device       cpu | cuda                (ONNX backend; falls back to CPU)
--conf         confidence threshold      (default 0.25; lower for dense scenes)
--iou          NMS IoU threshold         (default 0.50)
--multi-label  one detection per class > conf per anchor (matches Ultralytics val mAP)
--save-txt     dir to write predictions  ('class conf x1 y1 x2 y2')
--out          dir for annotated outputs  --no-save / --quiet
```

See `tests/run_tests.sh` for the 16-test robustness battery.

### Benchmark mode, on-device accuracy and tracking (v1.2.0)

```bash
# cold probe run (10 warm-up + 50 timed forwards on a gray 640 probe) plus per-stage stats of the
# dataset pass, written as one yolomaster-bench/v1 JSON (the schema the Android / iOS Bench tabs will share)
yolomaster_edge -m model.onnx -s images/ --bench cold --bench-json bench.json --no-save --quiet
# sustained: a 2-minute loop, cold vs slowest-quarter median, throttle percentage, one-second sparkline
yolomaster_edge -m model.onnx -s images/ --bench sustained --bench-minutes 2 --bench-json sustained.json
# accuracy: a second pass at the val protocol (conf 0.001, iou 0.7, multi-label, max_det 300) scored
# in-process; equals scripts/eval_map.py on the txt dump to four decimals. Labels dir or 'auto'
# (.../images/... -> .../labels/...) for dataset.yaml sources such as datasets/coco500/coco500.yaml
yolomaster_edge -m model.onnx -s datasets/coco500/coco500.yaml --accuracy auto --bench-json acc.json
# score an existing txt dump the same way
yolomaster_score preds_dir images_dir labels_dir [--per-class]
# multi-object tracking on video: ids on the annotated mp4, --save-txt gains a 7th column
yolomaster_edge -m model.onnx -s clip.mp4 --track botsort --save-txt tracks/
# TensorRT / ORT-CUDA builds: --cpu-preproc (reference path), --cuda-graph (TensorRT graph replay)
```

GPU builds (`-DUSE_CUDA_PREPROC=ON`, needs nvcc) preprocess on the GPU for TensorRT and the ORT
CUDA EP and can replay the TensorRT frame as a CUDA graph; numbers and the timing contract are in
`GPU_PREPROC_RESULTS.md`. `scripts/make_coco_subset.py` builds the 500-image COCO val subset and `scripts/package_eval_sets.sh`
packages it with `visdrone50/` as release assets. Percentiles are floor rank
(`sorted[min(int(q * n), n - 1)]`), the convention of the phone Bench tabs; `sustained` is the
median of the slowest quarter. `botsort` adds sparse-optical-flow camera motion compensation
(needs OpenCV `video` + `calib3d`, `-DUSE_GMC=ON`, the default); `bytetrack` is the same
association without it. The same tracker runs in the API server (`track=` on `/v1/video` and
`/v1/stream`), and `POST /v1/bench` returns the same JSON from a server worker.

**macOS (Core ML Runner 1.2.0, branch `dev/v1.2.0-mac`).** The same features on the Swift runner,
sharing the C++ scorer, tracker and statistics through the portable core in
`mac/Sources/YOLOMasterCore` (compiled by both CMake and the Swift package):

```bash
swift build -c release --package-path mac
B=$(swift build -c release --package-path mac --show-bin-path)/yolomaster-coreml
$B --model v0.1-N.mlpackage --source coco500/images --accuracy coco500/labels --save-txt val/ --bench-json acc.json
$B --model v0.1-N.mlpackage --source images/ --bench sustained --bench-minutes 2 --bench-json sustained.json
$B --model v0.1-N.mlpackage --source clip.mp4 --track botsort --save-txt tracks/ --out tracked.mp4
$B --model v0.1-N.mlpackage --source images/ --cpu-preproc --dump-input dumps/   # Metal vs CPU preprocessing parity
bash mac/tests/run_mac_tests.sh   # MODEL=... COCO500=... : the Mac battery
```

The app gains a Bench section (cold / sustained / accuracy, Save JSON), a Tracking picker for
video and a Preprocess device picker (Metal GPU letterbox straight into the Core ML input, zero
copy from the camera). BoT-SORT's camera motion on macOS comes from Vision's translational
registration. See `mac/RELEASE_NOTES-1.2.0.md`.

Measured on an Apple M4 Max (macOS 26.3, Core ML GPU compute unit, Metal preprocessing,
`mac/tests/run_mac_tests.sh`, 12/12):

| model | coco500 mAP50 / mAP50-95 on Core ML | Linux ORT-CPU fp32, same images | preprocess CPU -> Metal |
|---|---|---|---|
| v0.1-N (COCO) | 0.5931 / 0.4306 | 0.5940 / 0.4309 | 2.59 -> 1.83 ms |
| v0.1-seg-N (COCO, boxes) | 0.5860 / 0.4271 | - | 2.56 -> 1.93 ms |

The in-process number equals `scripts/eval_map_standalone.py` on the runner's own `--save-txt`
dump within 0.0001 (ultralytics' unstable `argsort` on the many fp16 confidence ties decides the
4th decimal), the Metal input tensor is within 0.00294 of the Linux `preprocess_nchw` rule on the
same decoded pixels (the CUDA kernel: 0.0029) and switching the preprocessing device moves
coco500 mAP50-95 by 0.0005 at most.

## 🤖 Jetson Orin (Native TensorRT)

A prebuilt aarch64 runner for **Jetson Orin** (Nano / NX / AGX) on **JetPack 7** is attached to the [Releases](https://github.com/skywalker-lt/yolo-master-edge/releases) page. It bundles OpenCV and uses JetPack's TensorRT + CUDA; the per-device FP16 engine is built once with the included script.

```bash
tar xzf yolomaster_edge-jetson-orin-jp7.tar.gz && cd yolomaster_edge-jetson-orin-jp7
./build_engine.sh    # builds the FP16 engine for this device (once, ~10-15 min)
./yolomaster_edge --model models/esmoe_n_fp16.engine --source <img|dir> --classes visdrone --out out
```

On an Orin Nano 4 GB the FP16 engine runs at **35.7 FPS** (27.8 ms) with **mAP50-95 0.2029 (−0.34% vs FP32)**. FP16 is the recommended target on this model, its area-attention does not quantize, so INT8 is both slower and less accurate here. To build from source, the [`jetson/`](jetson/) scripts drive the engine build and packaging; see [`jetson/README.md`](jetson/README.md) and [`jetson/DEPLOYMENT_LOG.md`](jetson/DEPLOYMENT_LOG.md).

## 📊 Results

Inference performed on full 548 VisDrone validation images against the PyTorch original (`mAP50-95 = 0.2036`), using identical settings (conf 0.001, NMS IoU 0.7, multi-label).

| Inference Backend | Device | mAP50-95 | Δ vs PyTorch | End-to-end Latency | FPS |
| :------------------------ | :------- | :------- | :----------- | :------ | :---- |
| ONNX | CPU | 0.2034 | −0.02%  | 40 ms | 25.0  |
| ONNX (CUDA) | H200 SXM | 0.2033 | −0.03% | 7.8 ms  | 128   |
| ONNX (CUDA) | RTX 5070Ti Laptop | 0.2033 | −0.03%  | 9.0 ms  | 111   |
| NCNN | CPU | 0.2034 | −0.02% | 80 ms | 12.5  |
| NCNN (Vulkan) | RTX 5070Ti Laptop | 0.2034 | −0.02%  | 20.2 ms | 49.5  | 
| MNN | CPU | 0.2034 | −0.02% | 74 ms | 13.5  |
| MNN (OpenCL) | RTX 5070Ti Laptop | 0.2034 | −0.02%  | 19.1 | 52.4  | 
| INT8 mixed ¹ | CPU | 0.1952 | −0.84% | 137 ms  | 7.2   |
| TensorRT FP16 | Jetson Orin Nano 4GB | 0.2029 | −0.34% | 27.8 ms | 35.7 |
| Core ML | Apple M4 Max | see ² | see ² | 17.4 ms | 57.4  |

CPU latencies are x86 @ 4 threads on one host; mAP is identical across FP32 formats because they are of the same graph. The Jetson row is a native TensorRT FP16 engine, measured on-device.

> ¹ INT8 is *slower* than FP32 on CPU, its throughput payoff needs INT8 tensor cores, not x86 CPUs. The CPU INT8 result is an **accuracy** proof (−0.84%, within budget); on the actual accelerator, note that even on the Orin's tensor cores FP16 wins here (the attention doesn't quantize, see the TensorRT row and [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) Section 9).

> ² Since Core ML Runner 1.2.0 the macOS runner scores itself in process (the same C++ scorer as the Linux CLI): on coco500 v0.1-N reaches 0.4306 mAP50-95 on Core ML vs 0.4309 on ORT-CPU fp32 (see the v1.2.0 section). The VisDrone EsMoE-N figure for this row is not measured yet; the latency stays the 1.1 measurement.

See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) for the full methodology, INT8 quantization deep-dive, and numerical parity analysis.


## 🤝 Contributing

Contributions are welcome! If you find any issues or have suggestions for improvements, please feel free to open an issue or submit a pull request on the [project repository](https://github.com/skywalker-lt/yolo-master-edge).
