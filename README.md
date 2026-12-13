# Foot ulcer segmentation with a small U-Net

A study project: mark the wound pixels in a photo of a foot.

**Not for clinical use.** It has not been validated on any patient population and must not inform diagnosis or treatment.

## Results

Test set: 200 images, scored once, after every setting had been chosen on validation data.

| Model | Dice | IoU | Pooled Dice | Pooled IoU |
|---|---|---|---|---|
| Predict "no wound" everywhere | 0.025 | 0.025 | 0.000 | 0.000 |
| Logistic regression on pixel colour | 0.324 | 0.244 | 0.419 | 0.265 |
| Small U-Net (1.9M parameters) | **0.750** | **0.655** | 0.840 | 0.725 |

Dice and IoU are averaged per image; an image with no wound scores 1 if nothing is predicted and 0 otherwise. "Pooled" adds up the pixels of all images first, so large wounds dominate it.

U-Net validation Dice was 0.769.

## Where it fails

| Wound size (images with a wound, in thirds of 65) | Mean U-Net Dice |
|---|---|
| Smallest (under 0.39% of the image) | 0.60 |
| Middle (up to 1.09%) | 0.81 |
| Largest (up to 7.7%) | 0.87 |

- Median Dice is 0.86, but 9 of 200 images score 0 and 30 score below 0.5.
- Of the 5 images with no wound, only 2 are predicted as empty.
- In the zero-score cases I looked at, most wounds are tiny. One is on a second foot at the edge of the frame.
- Performance across skin tones was not measured; there are no labels for it here.

Example images are left out because the repository that provides them has no licence file.

## Data

[FUSeg](https://github.com/uwm-bigdata/wound-segmentation/tree/master/data/Foot%20Ulcer%20Segmentation%20Challenge) (Foot Ulcer Segmentation Challenge), from the AZH Wound and Vascular Center, at commit `7636858`. All images are 512×512. No licence file was found, so no dataset images are redistributed here.

The official test folder has no masks, so the splits are:

| Split | Images | Source | Use |
|---|---|---|---|
| fit | 602 | official train | training |
| val | 151 | official train | choosing epoch and threshold |
| test | 200 | official validation | final score |

These scores are therefore **not comparable to the challenge leaderboard**.

### Leakage

The official train and validation folders share images: some exact copies, and many repeat photos of the same foot. There are no patient IDs, so `split.py` compares 32×32 grayscale thumbnails, groups pairs with correlation above 0.83 (chosen by looking at example pairs), keeps each group in one split, and drops the 57 training images grouped with a test image.

This is only a partial fix. The same patient photographed from another angle can still appear in two splits.

## Method

- **Baseline:** logistic regression on a pixel's R, G, B values, fitted on 2,000 random pixels per training image. Threshold 0.15.
- **U-Net:** four down and four up levels with skip connections, starting at 16 channels. Input resized to 256×256, random flips, cross-entropy plus Dice loss, Adam (learning rate 0.001, cosine schedule), batch 16, 60 epochs. Best epoch 39, threshold 0.4. Scored at 512×512.

GPU training is not exactly repeatable: two runs gave validation Dice 0.768 and 0.769 with different best epochs.

## Run it

Python 3.11 on Windows with an NVIDIA GPU. Copy the dataset's `train` and `validation` folders into `data/`, then:

```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\pip install numpy==1.26.4 pillow==12.3.0 scikit-learn==1.4.1.post1
.venv\Scripts\python split.py
.venv\Scripts\python baseline.py
.venv\Scripts\python train.py
.venv\Scripts\python evaluate.py
```

`python common.py` and `python unet.py` run small self-checks on the metrics and the network shape.

## Citation

Wang, C., Anisuzzaman, D.M., Williamson, V. et al. Fully automatic wound segmentation with deep convolutional neural networks. *Sci Rep* 10, 21897 (2020). https://doi.org/10.1038/s41598-020-78799-w
