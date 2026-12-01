# CelebA Multi-Face Detection

Finds and names several celebrities in one image. On a group image of all 44 celebrities, tiled inference identified 33 of the 44 (`predicted_results/pred_group44_v2.json`). On held-out synthetic test grids, the YOLOv8m model reached 0.995 mAP50.

Phase 2 of an IE 7615 project. Phase 1 is [celeba-face-identification](https://github.com/harish2412/celeba-face-identification).

## About the project

This was a Group 6 project for IE 7615 Deep Learning for AI at Northeastern University. The team was Gayatri Nair, Harrish Ebi Francis Peter Joshua, Priyanka Raj Rajendran, and me. The milestone report is `IE7615_Milestone2_Group6.pdf`.

Phase 1 identified one face per photo. This phase moves toward the class attendance idea, where many people appear in one picture.

## How it works

```mermaid
flowchart LR
    R[CelebA photos of 44 people] --> A[Augment to 100 each]
    A --> S[10,000 synthetic grids]
    S --> Y[Train YOLOv8m]
    Y --> T[Tiled inference on a group image]
```

**Data.** 44 CelebA celebrities are selected, and each gets 100 augmented images with flips, small rotations, color changes, blur, and resizing. These faces are pasted into 10,000 synthetic 1024×1024 images laid out as 2×2, 3×3, or 4×4 grids, with YOLO labels. The images are split 80/10/10 into 8,000 train, 1,000 validation, and 1,000 test.

**Training.** YOLOv8m starts from `yolov8m.pt` and trains at image size 896 with mixed precision on an A100. Training was set for 100 epochs with patience 25 and stopped after 51.

**Group image.** The notebook builds a 2048×1536 image with one face of each of the 44 celebrities. The faces come from the same augmented images used to build the training grids. Inference runs on overlapping tiles and merges the results.

## Results

| Test | Result | Source |
|---|---|---|
| Synthetic test grids, 1,000 images and 8,458 faces | 0.995 mAP50 and 0.995 mAP50-95 | notebook cell 10 output |
| Group image, first tiling (1280 px tiles, confidence 0.2) | 32 of 44 identified | `predicted_results/pred_group44.json` |
| Group image, second tiling (1536 px tiles, confidence 0.12) | 33 of 44 identified | `predicted_results/pred_group44_v2.json` |

The test grids are built the same way as the training grids, so the 0.995 says little about real photos. The group image is a harder test, but its faces also come from the training pool. Neither is a test on real group photos.

## Tech

- Ultralytics YOLOv8 and PyTorch
- Pillow and OpenCV
- Google Colab with an A100 GPU

## How to run

The trained weights are stored with Git LFS, so install it before cloning.

```bash
git lfs install
git clone https://github.com/harish2412/celeba-multi-face-detection.git
pip install ultralytics
```

Run the trained model on an image.

```python
from ultralytics import YOLO

model = YOLO("models/weights/best.pt")
results = model.predict("your_image.jpg", imgsz=896, conf=0.12)
```

The class names in `configs/data.yaml` are CelebA identity IDs. `configs/id_remap.json` maps those IDs to the model's class indexes.

To rebuild the data and retrain, run `CelebAObjectDetection.ipynb` in Colab. It expects the CelebA images in Google Drive.

## Project structure

```
CelebAObjectDetection.ipynb     Augmentation, synthetic grids, training, and inference
IE7615_Milestone2_Group6.pdf    Milestone report
configs/
  data.yaml                     YOLO dataset config with the 44 class names
  id_remap.json                 CelebA ID to class index map
models/weights/                 best.pt and last.pt (Git LFS)
predicted_results/              Annotated group images and detection JSON
```
