---
permalink: /09/bonus.html
---

# BONUS: Detection, Segmentation, and Advanced Vision

## Object Detection

### Computer Vision: Medical Applications

Medical image analysis uses detection and segmentation for tasks such as these.

- **Nodule detection** in chest CT / lung scans
- **Cell counting** in microscopy images
- **Polyp detection** in colonoscopy
- **Surgical instrument tracking** in robotic surgery
- **Fracture detection** in skeletal X-rays
- **Organ segmentation** for surgical planning and volume measurement
- **Tumor delineation** for radiation treatment planning and growth monitoring
- **Cell segmentation** in microscopy for counting and morphology analysis
- **Tissue type differentiation** (gray/white matter, cerebrospinal fluid in brain MRI)
- **Vessel segmentation** for angiography analysis
- **Wound measurement** from photographs

Image classification tells you _what's_ in an image. Object detection tells you _what_ and _where_. It's the difference between "this chest X-ray contains a nodule" and "there is a 12mm nodule in the right upper lobe." In clinical settings, location matters — a radiologist needs to know not just that something is abnormal, but exactly where to look.

The output of a detection model is a set of **bounding boxes**, each with a class label and a confidence score.

![](media/object_detection_example.png)

### Object Detection: Key Concepts

- **Bounding Boxes**: Rectangles that localize objects, represented as `(x_min, y_min, x_max, y_max)` or `(x_center, y_center, width, height)`.
- **IoU (Intersection over Union)**: Measures overlap between predicted and ground-truth regions. `IoU = |X∩Y| / |X∪Y|`. For detection evaluation, also check the class and match each reference object at most once. Apply the same overlap threshold to all models in a comparison.
- **Dice Coefficient**: `2|X∩Y| / (|X|+|Y|)` — closely related to IoU, the standard metric for medical segmentation. Values range from 0 (no overlap) to 1 (perfect overlap).
- **Non-Maximum Suppression (NMS)**: Detectors generate multiple overlapping predictions for the same object. NMS keeps the highest-confidence box and discards others with IoU above a threshold.
- **mAP (mean Average Precision)**: The standard detection metric, averaging precision across recall levels and classes. `mAP@0.5` uses IoU threshold 0.5.

![](media/iou_diagram.png)

### Detector Families

| Approach | Examples | How It Works | Tradeoff |
| :--- | :--- | :--- | :--- |
| **Two-stage** | Faster R-CNN, Mask R-CNN | 1. Generate region proposals 2. Classify each region | More accurate, slower |
| **One-stage** | YOLO, SSD, RetinaNet, FCOS | Predict boxes + classes in one pass | Faster, sometimes less accurate |
| **Anchor-free** | FCOS, CenterNet | Predict object centers + sizes directly (no predefined box templates) | Simpler, competitive accuracy |

![](media/one_vs_two_stage_detectors.png)

### Detection with torchvision

`torchvision.models.detection` provides pre-trained detection models. Most use a **Feature Pyramid Network (FPN)** on top of the backbone — FPN builds feature maps at multiple resolutions so the model can detect both small and large objects (a 3-pixel nodule and a full-lung opacity need different scales).

#### Reference Card: torchvision.models.detection

| Model | Function | Backbone | Speed | Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **Faster R-CNN** | `fasterrcnn_resnet50_fpn(weights="DEFAULT")` | ResNet-50 + FPN | Medium | High |
| **FCOS** | `fcos_resnet50_fpn(weights="DEFAULT")` | ResNet-50 + FPN | Medium | High |
| **RetinaNet** | `retinanet_resnet50_fpn_v2(weights="DEFAULT")` | ResNet-50 + FPN | Medium | High |
| **SSD** | `ssd300_vgg16(weights="DEFAULT")` | VGG-16 | Fast | Moderate |
| **SSDLite** | `ssdlite320_mobilenet_v3_large(weights="DEFAULT")` | MobileNetV3 | Very fast | Moderate |

Most pre-trained detection models are trained on **COCO** (Common Objects in Context) — a large-scale detection dataset with 80 everyday object classes like person, car, cat, and chair. For medical applications, you'd fine-tune on your own annotated dataset.

#### Code Snippet: Inference with Pretrained Faster R-CNN

```python
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.utils import draw_bounding_boxes
from torchvision.transforms.functional import to_pil_image

# Load pretrained model
weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)
model.eval()

# Prepare image
preprocess = weights.transforms()
img_tensor = preprocess(img)

# Run inference
with torch.no_grad():
    predictions = model([img_tensor])[0]

# Filter by confidence
keep = predictions["scores"] > 0.7
boxes = predictions["boxes"][keep]
labels = predictions["labels"][keep]
scores = predictions["scores"][keep]

# Visualize
label_names = [weights.meta["categories"][l] for l in labels]
result = draw_bounding_boxes(
    (img_tensor * 255).byte(), boxes, label_names, width=3
)
to_pil_image(result).show()
```

### Ultralytics YOLO

For the fastest path to object detection in practice, **Ultralytics YOLO** provides a batteries-included API:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # load pretrained YOLO11-nano
results = model("chest_xray.png")
results[0].show()  # display with bounding boxes

# Fine-tune on custom dataset
model.train(data="my_dataset.yaml", epochs=50)
```

### From a bounding box to a mask

Suppose a training image contains an L-shaped target. The smallest box covers rows 1 through 3 and columns 2 and 3. A mask marks the four target pixels individually.

| Pixel row | Column 1 | Column 2 | Column 3 | Column 4 |
| :--- | :---: | :---: | :---: | :---: |
| 1 | . | Target | Target | . |
| 2 | . | Target | . | . |
| 3 | . | Target | . | . |
| 4 | . | . | . | . |

The box contains six pixels. Labeling the entire box as target adds two background pixels. Use the mask when the measurement depends on target area.

## Image Segmentation

Segmentation is the most detailed form of visual understanding — it classifies every pixel in an image. Instead of one label per image (classification) or boxes around objects (detection), segmentation produces a **mask** that precisely outlines each region of interest. This matters clinically: a bounding box around a tumor tells you roughly where it is, but a segmentation mask tells you its exact shape, volume, and boundaries — critical for surgical planning and radiation therapy.

![](media/segmentation_example.png)

### Types of Segmentation

- **Semantic segmentation**: Labels every pixel with a class. All pixels of the same class get the same label (e.g., all "lung" pixels are one color). Does not distinguish between instances.
- **Instance segmentation**: Like semantic segmentation, but also distinguishes between individual objects (e.g., "cell #1" vs "cell #2").
- **Panoptic segmentation**: Combines both — every pixel gets a class AND an instance ID.

![](media/semantic_segmentation_illustration.png)

![](media/organ_segmentation.png)

![](media/tumor_segmentation.png)

### U-Net Architecture

**U-Net** (Ronneberger et al., 2015) was designed specifically for biomedical image segmentation and remains the dominant architecture for medical imaging. It works remarkably well even with very limited training data.

> **tl;dr** — U-Net uses a U-shaped encoder-decoder CNN. The encoder extracts features at increasing granularity using convolutions and pooling. The decoder upsamples these features back to the original image size. Skip connections link encoder features to the decoder, combining "what" (semantic context) with "where" (spatial detail) for precise segmentation.

![](media/unet_architecture_diagram.png)

**Key components**:

1. **Encoder**: Like a classification CNN — `Conv → ReLU → MaxPool` blocks with doubling filters (64 → 128 → 256 → 512). Reduces spatial resolution while extracting increasingly abstract features.
2. **Bottleneck**: Deepest point with the most abstract features.
3. **Decoder**: Mirrors the encoder — `Upsample → Conv → ReLU` blocks that recover spatial resolution.
4. **Skip Connections**: The critical innovation — encoder feature maps are concatenated with decoder maps at matching resolutions, combining spatial detail with semantic context.
5. **Output Layer**: 1×1 convolution → `Sigmoid` (binary) or `Softmax` (multi-class).

### Loss Functions for Segmentation

Standard cross-entropy works but struggles with the extreme class imbalance common in medical segmentation (e.g., a small tumor in a large image). Specialized losses like **Dice Loss** optimize overlap directly, making them less sensitive to imbalance.

#### Reference Card: Segmentation Loss Functions

| Loss | Signature | Best For | Key Behavior |
| :--- | :--- | :--- | :--- |
| **BCEWithLogitsLoss** | `nn.BCEWithLogitsLoss()` | Binary segmentation, balanced classes | Pixel-level cross-entropy with sigmoid built-in |
| **CrossEntropyLoss** | `nn.CrossEntropyLoss(weight=class_weights)` | Multi-class segmentation | Pass `weight` tensor for class balancing |
| **Dice Loss** | `smp.losses.DiceLoss()` | Imbalanced classes (most medical tasks) | Optimizes $$ 1 - (2|X∩Y|) / (|X|+|Y|) $$ directly |
| **Jaccard Loss** | `smp.losses.JaccardLoss()` | Similar to Dice | Optimizes $$ 1 - |X∩Y| / |X∪Y|$$ , slightly different gradients |
| **Focal Loss** | `smp.losses.FocalLoss()` | Severe class imbalance | Downweights easy pixels, γ parameter controls focus |
| **BCE + Dice** | Sum both losses | General-purpose | Combines pixel-level and region-level optimization |

### Segmentation with Packages

Rather than implementing U-Net from scratch, established libraries provide pre-built architectures with pre-trained encoders.

#### `segmentation_models_pytorch` (smp)

The most popular segmentation library — provides U-Net, U-Net++, FPN, DeepLabV3+, and more, with any pre-trained encoder as the backbone.

Key parameters for `smp.Unet()`:

- **`encoder_name`** (str): Backbone architecture (e.g., `"resnet18"`, `"efficientnet-b0"`, `"mobilenet_v2"`)
- **`encoder_weights`** (str): Pre-trained weights (e.g., `"imagenet"`) or `None`
- **`in_channels`** (int): Input channels (3 for RGB, 1 for grayscale)
- **`classes`** (int): Number of output segmentation classes
- **`activation`** (str/None): Output activation (`"sigmoid"` for binary, `None` for logits)

Returns an `nn.Module` with `.encoder`, `.decoder`, `.segmentation_head` attributes.

#### Reference Card: smp Architectures

| Architecture | Function | Best For |
| :--- | :--- | :--- |
| **U-Net** | `smp.Unet(...)` | General-purpose, medical imaging standard |
| **U-Net++** | `smp.UnetPlusPlus(...)` | Nested skip connections, improved boundary accuracy |
| **FPN** | `smp.FPN(...)` | Multi-scale features, good for varied object sizes |
| **DeepLabV3+** | `smp.DeepLabV3Plus(...)` | Strong at multi-scale context with dilated convolutions |

#### `torchvision.models.segmentation`

`torchvision` also provides pre-trained segmentation models:

| Model | Function | Architecture |
| :--- | :--- | :--- |
| **DeepLabV3** | `deeplabv3_resnet50(weights="DEFAULT")` | Dilated convolutions (filters with spacing between elements to see a wider area without more parameters) + ResNet-50 |
| **FCN** | `fcn_resnet50(weights="DEFAULT")` | Fully Convolutional Network (replaces all dense layers with convolutions so it works on any input size) + ResNet-50 |
| **LRASPP** | `lraspp_mobilenet_v3_large(weights="DEFAULT")` | Lightweight mobile segmentation head + MobileNetV3 — fast, lower accuracy |

For specialized medical imaging workflows (3D volumes, DICOM series, medical-specific transforms and architectures), see **[MONAI](https://monai.io/)** — a PyTorch framework built specifically for healthcare imaging that extends `torchvision`-style segmentation with 3D support, medical-specific losses, and clinical data loaders.

#### Code Snippet: U-Net with smp

```python
import segmentation_models_pytorch as smp

# Create U-Net with pretrained ResNet-18 encoder
model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights="imagenet",
    in_channels=1,         # grayscale chest X-ray
    classes=1,             # binary: lung vs background
    activation="sigmoid",
)

# Dice loss for training
loss_fn = smp.losses.DiceLoss(mode="binary")

# Training is the same PyTorch loop as classification
# but inputs are images and targets are masks
for images, masks in train_loader:
    optimizer.zero_grad()
    outputs = model(images)
    loss = loss_fn(outputs, masks)
    loss.backward()
    optimizer.step()
```

### Read the denominator behind a heatmap

An imaging team colors clinics by the count of scans flagged for manual review. Clinic A looks busiest on the count map. Clinic B has the higher flag rate.

| Clinic | Scans reviewed | Flags | Flags per 100 scans |
| :--- | ---: | ---: | ---: |
| A | 1,000 | 40 | 4 |
| B | 200 | 20 | 10 |

Use counts to staff the review queue. Use rates to decide which clinic's imaging process to investigate, keeping the scan totals visible.

## Advanced Topics & The Bigger Picture

Computer vision is evolving rapidly. Here's what's on the frontier — concepts to be aware of, not necessarily to implement today.

### Vision Transformers (ViTs)

Transformers — the architecture behind GPT and BERT — have been adapted for images. A **Vision Transformer** splits an image into patches (e.g., 16×16 pixels) and processes them as a sequence of tokens with self-attention, excelling at capturing **global relationships** across the entire image.

![](media/vit_diagram.png)

```python
import timm
model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=2)
```

### Foundation Models for Vision

- **SAM (Segment Anything)** — given any image and a prompt (point, box, or text), produces a segmentation mask for objects it has never seen.
- **CLIP** — learns visual concepts from natural language, enabling zero-shot image classification via text prompts.
- **BiomedCLIP** — CLIP variant trained on biomedical image-text pairs from PubMed.

### Explainability in Medical CV

For clinical adoption, models must be interpretable. **Grad-CAM** uses gradients to produce heatmap overlays showing which image regions most influenced the prediction. Regulatory bodies (FDA, CE marking) increasingly require explainability, and clinicians won't trust a model they can't understand.

![](media/grad_cam_example.png)

### Self-Supervised Learning

Most medical images are unlabeled. Self-supervised methods learn visual features from unlabeled data by solving pretext tasks (predicting rotations, reconstructing masked patches), then fine-tune for clinical tasks with very few labels. Key approaches: contrastive learning (SimCLR, MoCo), masked image modeling (MAE), and DINOv2.

### 3D & Volumetric Imaging

Many medical modalities produce 3D volumes (CT, MRI). **3D U-Net** and `nn.Conv3d` extend segmentation to volumes; **TorchIO** and **MONAI** provide specialized transforms and data loading for volumetric workflows.

## Earlier notebook examples

The following optional notebooks use additional packages and downloadable
weights or datasets. They are exploratory examples from the prior lecture.

- [Loading DICOM](https://github.com/christopherseaman/datasci_223/blob/main/09/demo/01a_dicom_loading.ipynb)
- [Torchvision transforms](https://github.com/christopherseaman/datasci_223/blob/main/09/demo/01b_torchvision_transforms.ipynb)
- [Torchvision transfer learning](https://github.com/christopherseaman/datasci_223/blob/main/09/demo/02_transfer_learning.ipynb)
- [Object detection](https://github.com/christopherseaman/datasci_223/blob/main/09/demo/03a_detection.ipynb)
- [Image segmentation](https://github.com/christopherseaman/datasci_223/blob/main/09/demo/03b_segmentation.ipynb)
