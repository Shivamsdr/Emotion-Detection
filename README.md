# Facial Emotion Detection

Real-time and static-image facial emotion detection built with PyTorch, OpenCV, and the Hugging Face Vision Transformer model `trpakov/vit-face-expression`.

OpenCV Haar cascades locate frontal faces in each frame, and the Vision Transformer classifies cropped faces across seven expression classes: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, and `surprise`.

## Project Structure

```
Emotion-Detection/
  main.py                       Webcam and video stream emotion detection
  model.py                      Face detection, ViT classification, and frame annotation
  test_model.py                 Static image CLI inference
  tests/
    test_emotion_detector.py    Unit and integration tests
  images/                       Local input images, snapshots, and annotated outputs
  requirements.txt              Python dependencies
```

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Static Image Inference

Place an image at `images/test.jpg` or pass any image path:

```powershell
python test_model.py images/test.jpg
python test_model.py images/test.jpg --output images/annotated.jpg --show
```

Options:
- `-o`, `--output`: Save the annotated image to disk.
- `--show`: Display the annotated image in a preview window.
- `--no-bars`: Hide the top-3 emotion probability bars.

## Webcam and Video Inference

```powershell
python main.py
python main.py --camera 1 --interval 10
python main.py --source path/to/video.mp4
```

Options:
- `--camera`: Webcam device index (default: `0`).
- `--source`: Path to a video file instead of a live webcam.
- `--interval`: Run classification every N frames (default: `5`).
- `--no-flip`: Disable horizontal mirroring for webcam frames.
- `--no-bars`: Hide the top-3 emotion probability bars.
- `--headless`: Run without opening an OpenCV window.
- `--max-frames`: Stop automatically after N frames (`0` for unlimited).

Window controls:
- `Q`, `Esc`, or closing the window exits the program.
- `S` saves an annotated snapshot under `images/`.

The first run downloads the pretrained model weights to the local Hugging Face cache; subsequent runs reuse the cached files offline.

## Running Tests

Install `pytest` if it is not already present, then run the suite:

```powershell
pip install pytest
pytest
```

## Limitations

- Predicted probabilities reflect model confidence scores rather than ground-truth emotional state.
- Haar cascade face detection can miss faces under poor lighting, occlusion, or non-frontal angles.
- Bounding boxes and scores are reused between inference intervals (`--interval`), so overlays can lag rapid movement.

## Model Reference

- Pretrained classifier: https://huggingface.co/trpakov/vit-face-expression
