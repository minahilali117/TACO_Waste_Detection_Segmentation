================================================================================
TACO WASTE DETECTION & SEGMENTATION PROJECT
================================================================================

Deep Learning for Environmental Sustainability
Task 1: Object Detection (YOLOv8) & Semantic Segmentation (Custom U-Net)

Authors: i220849, i220832
Date: November 2025

================================================================================
PROJECT OVERVIEW
================================================================================

This project implements two complementary approaches for waste detection:
1. YOLOv8 Object Detection - Real-time bounding box detection (25 marks)
2. Custom U-Net Segmentation - Pixel-level semantic segmentation (25 marks)

Dataset: TACO (Trash Annotations in Context)
Classes: Top 5 most frequent waste categories
Environment: Kaggle GPU (P100/T4)

================================================================================
DEPENDENCIES
================================================================================

Python Version: 3.8+
Required Packages:

Core Deep Learning:
  - torch >= 1.10.0
  - torchvision >= 0.11.0
  - ultralytics >= 8.0.0 (YOLOv8)

Computer Vision & Image Processing:
  - opencv-python-headless >= 4.5.0
  - albumentations >= 1.3.0
  - pycocotools >= 2.0.0
  - Pillow >= 8.0.0

Data Science & Visualization:
  - numpy >= 1.21.0
  - pandas >= 1.3.0
  - matplotlib >= 3.4.0
  - seaborn >= 0.11.0
  - scikit-learn >= 0.24.0

Optional (for advanced segmentation):
  - segmentation-models-pytorch >= 0.3.0

================================================================================
INSTALLATION INSTRUCTIONS
================================================================================

Option 1: Using pip (recommended for Kaggle)
---------------------------------------------
pip install ultralytics albumentations segmentation-models-pytorch \
            opencv-python-headless pycocotools numpy pandas matplotlib \
            seaborn scikit-learn

Option 2: Using requirements.txt (if provided)
-----------------------------------------------
pip install -r requirements.txt

================================================================================
DATASET SETUP
================================================================================

1. Download TACO dataset from Kaggle:
   https://www.kaggle.com/datasets/[dataset-name]

2. Extract to the following structure:
   /kaggle/input/tacotrashdataset/
   └── data/
       ├── images/
       └── annotations.json

3. Update DATASET_ROOT path in the notebook if needed:
   DATASET_ROOT = Path("/kaggle/input/tacotrashdataset/data")

================================================================================
RUN INSTRUCTIONS
================================================================================

1. Upload Notebook to Kaggle
-----------------------------
   - Go to https://www.kaggle.com/code
   - Click "New Notebook" → "Upload Notebook"
   - Upload: TACO_Waste_Detection_Segmentation.ipynb
   - Enable GPU: Settings → Accelerator → GPU (P100 or T4)
   - Set Internet: ON (for downloading pretrained weights)

2. Attach Dataset
-----------------
   - Click "Add Data" → Search "TACO"
   - Attach the TACO trash dataset

3. Run the Notebook
-------------------
   Execute cells sequentially:
   
   Section 1: Setup & Environment (5 cells)
   - GPU verification
   - Package installation
   - Import libraries
   - Set random seeds
   - Configure paths
   
   Section 2: EDA (4 cells)
   - Load annotations
   - Analyze class distribution
   - Visualize samples
   
   Section 3: Data Preprocessing (3 cells)
   - Filter to top 5 classes
   - Train/val split (80/20)
   - Prepare YOLO & U-Net datasets
   
   Section 4: Augmentation Analysis (5 cells)
   - Train YOLO with/without augmentation
   - Compare results
   
   Section 5: YOLOv8 Training (4 cells)
   - Configure hyperparameters
   - Train model (~30 epochs, ~45 min)
   - Evaluate on validation set
   - Visualize results
   
   Section 6: U-Net Training (8 cells)
   - Prepare segmentation masks
   - Define custom architecture
   - Train model (~20 epochs, ~30 min)
   - Visualize predictions
   - Augmentation comparison
   
   Section 7-9: Analysis & Conclusions (3 cells)
   - Model comparison
   - Discussion
   - Final summary

4. Total Runtime
----------------
   Expected: ~3-4 hours on Kaggle GPU (P100/T4)
   - YOLOv8 (no aug): ~20 min
   - YOLOv8 (with aug): ~45 min
   - YOLOv8 (main): ~45 min
   - U-Net (no aug): ~15 min
   - U-Net (with aug): ~30 min
   - U-Net (main): ~40 min
   - EDA & Preprocessing: ~15 min

================================================================================
OUTPUT FILES
================================================================================

All outputs saved to /kaggle/working/:

Models:
  - yolo_runs/taco_detection/weights/best.pt
  - yolo_runs/taco_noaug/weights/best.pt
  - yolo_runs/taco_aug/weights/best.pt
  - models/unet_best.pth
  - models/unet_noaug_best.pth
  - models/unet_aug_compare_best.pth

Visualizations (plots/):
  - class_distribution.png
  - objects_per_image.png
  - sample_1.png to sample_4.png
  - yolo_augmentation_comparison.png
  - yolo_training_curves.png
  - yolo_inference.png
  - unet_training_curves.png
  - unet_predictions.png
  - unet_augmentation_comparison.png

Datasets:
  - yolo_dataset/ (YOLO format with images & labels)
  - unet_dataset/ (U-Net format with images & masks)

================================================================================
DOWNLOADING RESULTS FROM KAGGLE
================================================================================

Option 1: Kaggle CLI (Recommended for large files)
---------------------------------------------------
1. Get API token: Kaggle Account → Create API Token → kaggle.json
2. Place kaggle.json at: %USERPROFILE%\.kaggle\kaggle.json (Windows)
3. Install CLI:
   pip install kaggle
4. Download outputs:
   kaggle kernels output i220849minahilali/notebook784e8ef08c -p C:\Downloads

Option 2: Browser Download (for smaller files)
-----------------------------------------------
1. Run notebook on Kaggle
2. Click "Files" → "Output" panel
3. Download individual files or output.zip

Option 3: Split Large Files (if >2GB download fails)
-----------------------------------------------------
Run this cell in the notebook:
```python
!split -b 500M /kaggle/working/output.zip /kaggle/working/output.zip.part_
from pathlib import Path
from IPython.display import FileLink, display
parts = sorted(Path('/kaggle/working').glob('output.zip.part_*'))
for p in parts:
    display(FileLink(str(p)))
```

Download parts, then reassemble (PowerShell):
```powershell
$parts = Get-ChildItem output.zip.part_* | Sort-Object Name
$out = [System.IO.File]::Create('output.zip')
foreach ($p in $parts) {
  $bytes = [System.IO.File]::ReadAllBytes($p.FullName)
  $out.Write($bytes,0,$bytes.Length)
}
$out.Close()
```

================================================================================
REPRODUCIBILITY
================================================================================

Random Seed: 42 (fixed across all frameworks)
Expected Variance: ±1% due to GPU non-determinism

To reproduce results:
1. Use same PyTorch/CUDA versions
2. Use same GPU type (P100 or T4)
3. Follow exact hyperparameters in notebook
4. Ensure SEED=42 is set before training

================================================================================
EVALUATION METRICS
================================================================================

YOLOv8 Object Detection:
  - Precision (P)
  - Recall (R)
  - mAP@50
  - mAP@50-95

U-Net Semantic Segmentation:
  - IoU (Intersection over Union)
  - Dice Coefficient
  - Per-class metrics

Augmentation Impact:
  - Percentage improvement for all metrics
  - Visual comparisons

================================================================================
GRADING RUBRIC
================================================================================

Total: 100 marks

1. Dataset EDA & Visualization         : 15 marks
2. Data Augmentation Analysis          : 10 marks
3. YOLOv8 Detection Model              : 25 marks
4. U-Net Segmentation Model            : 25 marks
5. Discussion & Conclusions            : 15 marks
6. Reproducibility & Clarity           : 10 marks

================================================================================
TROUBLESHOOTING
================================================================================

Issue: GPU not available
Solution: Enable GPU in Kaggle settings (Accelerator → GPU)

Issue: Dataset not found
Solution: Check DATASET_ROOT path and ensure dataset is attached

Issue: Out of memory (OOM)
Solution: Reduce batch size (BATCH_SIZE=4 or 8)

Issue: Package import error
Solution: Restart kernel and re-run installation cells

Issue: Training too slow
Solution: Ensure GPU is enabled and use mixed precision (amp=True)

Issue: Download fails (>2GB)
Solution: Use Kaggle CLI or split file method above

================================================================================
CONTACT & SUPPORT
================================================================================

For questions or issues:
- Check Kaggle discussion forums
- Review notebook comments and markdown cells
- Refer to official documentation:
  - YOLOv8: https://docs.ultralytics.com/
  - PyTorch: https://pytorch.org/docs/
  - Albumentations: https://albumentations.ai/docs/

================================================================================
LICENSE & ACKNOWLEDGMENTS
================================================================================

Dataset: TACO (Trash Annotations in Context)
Citation: https://tacodataset.org/

YOLOv8: Ultralytics (AGPL-3.0 License)
PyTorch: Facebook AI Research (BSD License)

This project is for educational purposes only.

================================================================================
END OF README
================================================================================
