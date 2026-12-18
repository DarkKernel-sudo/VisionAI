# 👁️ VisionAI – Real-Time Object Detection System

A real-time computer vision application that detects and identifies objects from a webcam, images or video using **YOLOv8**, with an interactive **Streamlit** dashboard and a lightweight OpenCV command-line mode. Models can be exported to **ONNX** for portability and **TensorRT** for GPU acceleration.

## Features
- Real-time webcam object detection
- 80 COCO object classes (optional class filter)
- Bounding boxes with object names and confidence percentages
- Live object counting per class
- Image and video detection with downloadable annotated output
- FPS counter and per-frame inference time
- Save results (annotated image + JSON + CSV)
- Configurable confidence and NMS IoU thresholds

## Tech stack
| Technology | Purpose |
|---|---|
| Python | Main language |
| YOLOv8 (Ultralytics) | Object detection |
| OpenCV | Image/video processing |
| PyTorch | Model inference |
| ONNX | Model portability |
| TensorRT | GPU acceleration |
| Streamlit | Interactive dashboard |

## Project structure
```
visionai/
├── app.py                # Streamlit dashboard (webcam / image / video)
├── cli.py                # OpenCV real-time window + file/image mode
├── visionai/
│   ├── detector.py       # YOLO wrapper: timing, filtering, counting
│   ├── utils.py          # drawing, FPS meter, result saving
│   └── export.py         # ONNX / TensorRT export
├── tests/test_utils.py
├── outputs/              # saved detections
└── requirements.txt
```

## Quick start
```bash
git clone https://github.com/DarkKernel-sudo/VisionAI.git
cd VisionAI
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py          # dashboard
python cli.py                 # webcam in an OpenCV window (q = quit, s = save frame)
```
Weights (`yolov8n.pt`) download automatically on first run.

### CLI examples
```bash
python cli.py --source video.mp4 --save          # annotate a video -> outputs/
python cli.py --source photo.jpg --conf 0.4      # single image + JSON/CSV
python cli.py --model yolov8n.onnx               # run an exported model
```

## ONNX & TensorRT
```bash
python -m visionai.export --weights yolov8n.pt --format onnx
python -m visionai.export --weights yolov8n.pt --format engine --half   # needs NVIDIA GPU + TensorRT
python cli.py --model yolov8n.engine --device 0
```
The detector loads `.pt`, `.onnx` and `.engine` files through the same interface. Run the commands above on your own hardware to benchmark; speed depends heavily on GPU/CPU and image size.

## Saved output format
Each saved detection produces `name_<timestamp>.jpg`, `.json` (counts, inference time, boxes) and `.csv` (one row per object).

## Tests
```bash
pytest
```

## Roadmap
- Object tracking (ByteTrack) with unique IDs
- Zone-based counting (line crossing)
- Custom-trained models and dataset fine-tuning
- Docker image and CI

## License
MIT
