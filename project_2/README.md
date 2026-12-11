# An Image Signal Processor From Raw

EE 513 Project 2 (Portland State University, Fall 2026). Crow Crossman.

## Problem

Raw file in, displayable image out, with every stage written from scratch: the classical pipeline, a learned denoiser trained on the noise model measured in Project 1, an ONNX deployment with measured latency, and a check of whether any of it helps an object detector. Same camera as Project 1: the Google Pixel 7a main camera.

## Results

Every value is in `results2.json`, with its uncertainty and what it was measured against; how each was made is under Method. Uncertainties are the spread over tiles, runs, scenes or boxes divided by the square root of their number.

| | Result | Measured against |
|---|---|---|
| **Demosaicing** | MHC 52.15 +/- 1.28 dB, bilinear 49.34 +/- 1.49 dB (SSIM 0.9981 and 0.9973) | 2 x 2-block reference from the averaged ISO 100 burst |
| White balance before MHC | +4.87 +/- 0.32 dB over white balance after (bilinear unchanged) | same |
| **Stage ablation**, ISO 100 | full pipeline 36.97 +/- 0.26 dB; black level skipped -28.16 +/- 0.41, lens shading skipped -9.44 +/- 0.80, denoising skipped -7.95 +/- 0.28, bilinear instead of MHC -1.06 +/- 0.18 dB | 15-frame average through the full pipeline without denoising, display image |
| Stage ablation, ISO 6399 | full pipeline 18.73 +/- 0.27 dB; lens shading skipped **+1.18 +/- 0.17** dB (the surprise) | same |
| **Denoising**, ISO 6399, PSNR / SSIM / LPIPS (display image) | noisy 15.24 / 0.063 / 0.400; non-local means 19.04 / 0.271 / 0.839; DnCNN 21.63 / 0.268 / 0.580 | average of frames 2 to 16 of the burst |
| Denoising, ISO 100 and 798 | non-local means wins on PSNR by 2.69 +/- 0.22 and 1.75 +/- 0.33 dB; the DnCNN wins on LPIPS | same |
| Noise-model mismatch | the network trained on the Project 1 model is 1.2 to 6.4 dB worse than one trained on the fitted model | same |
| **ONNX latency** (CPU, i5-1145G7, no GPU) | 88.4 +/- 1.8 ms per 512 x 512 plane; 5361 +/- 12 ms per full frame (4 planes of 2312 x 1736) | 20 runs after one discarded |
| int8 quantization | 44.5 +/- 1.3 ms and 2657 +/- 96 ms (about 2x faster, 164 to 55 kB); costs 3.05 +/- 0.42, 0.87 +/- 0.06, 0.049 +/- 0.005 dB at ISO 100, 798, 6399 | float model, same tiles |
| **Whole pipeline**, 4624 x 3472 frame | non-local means 394.9 +/- 82.6 s (98.5% denoising); DnCNN 10.5 +/- 0.4 s (52% network, 28% MHC); int8 DnCNN 8.0 +/- 0.3 s (MHC slowest) | 5 runs after a warm-up |
| **Detector** (Faster R-CNN, COCO, confidence 0.5, 11 scenes) | phone JPEG 58 objects, confidence 0.802 +/- 0.020; my pipeline 58, 0.749 +/- 0.022, agreement 0.486 +/- 0.085; minimal raw path 61, 0.765 +/- 0.021, agreement 0.659 +/- 0.069 | the phone's JPEG |
| Detector stages | color matrix hurts (-0.15 +/- 0.10), sRGB curve helps a little (+0.06 +/- 0.03), denoising and sharpening neutral | agreement with the phone, step by step |
| Tampering | noise of at most 2/255 per pixel aimed at the detector (PSNR 52.8 dB) turns 5 detections into 13, mostly invented people and animals; random noise of the same size only moves borderline boxes | the clean image |

## Reproduction

One command, from this folder:

```
bash reproduce.sh
```

It creates a Python 3.12 virtual environment with the pinned libraries in `requirements.txt` (CPU-only PyTorch), runs the 36 unit tests and stops if any fails, then reruns the classical-against-learned comparison and the ONNX latency on the two burst crops committed in `data/`, with the committed float and int8 models, and writes `outputs/reproduce_results.json`. About a minute after the install. To use an environment that already has the libraries (for example the course's, `uv sync --group learning`), run `VENV_PYTHON=/path/to/python bash reproduce.sh`.

The crops are 512 x 512 pixels of one region, aligned as a whole rather than in tiles, with no defect correction, so their numbers differ from the full-frame results above; for example, at ISO 6399 non-local means beats the DnCNN on this crop (25.33 and 22.49 dB on the display image), while over the full frame's 24 tiles the DnCNN wins. The full results come from `project2.ipynb`, run in order with the raw captures, which are not in the repository (about 3 hours on a laptop CPU, most of it non-local means and training; trained networks in `models/` are loaded instead of retrained).

## Demo

Run one raw file through the pipeline:

```
python tools/demo.py path/to/IMG.dng                 # int8 DnCNN, fluorescent white balance (defaults)
python tools/demo.py path/to/IMG.dng --denoiser float32
python tools/demo.py path/to/IMG.dng --denoiser nlm  # classical, several minutes
python tools/demo.py path/to/IMG.dng --stop_at denoise  # stop after a stage
```

`--stop_at` takes `black_level`, `defects`, `denoise`, `shading`, `white_balance`, `demosaic`, `color`, `tone` or `sharpen` (the default, the whole pipeline). The partial result is saved as `IMG_isp_<stage>.png` and `IMG_compare_<stage>.png`; before demosaicing each 2 x 2 Bayer block is shown as one pixel, and stages that are still linear are shown through the sRGB curve. With `--denoiser nlm`, denoising comes after demosaicing, as in the classical pipeline.

It reports the raw file's ISO, shutter, black level, clipped sites, median signal, a noise estimate and SNR, and the defective sites corrected; then the noise after denoising, the white balance gains and the display image's brightness and clipping; and the time of every stage. It saves `IMG_isp.png`, rotated upright, next to the raw file, and `IMG_compare.png`: the raw file with no processing (Bayer sites binned 2 x 2, shown through the sRGB curve), the phone's JPEG of the same name if there is one, and the pipeline's output, side by side. The black level and defect map come from the dark frames nearest the file's ISO and the flat field from `../captures/derived/`; without them it falls back to the DNG's black level and skips those stages, and says so. White balance defaults to the fluorescent gains measured on the ColorChecker (HW4), for indoor scenes; `--wb daylight` uses the outdoor chart gains, and `--wb grayworld` estimates them from the image, leaving out 2 x 2 blocks with a site near saturation, since clipped highlights read as gray and pull the gains toward 1. The DNG's as-shot white point is not used because it is fixed per session (see Detector).

## Method

The report gives the results as tables and figures. This section says how each stage was made and checked. Uncertainties are the spread over tiles, runs or frame pairs divided by the square root of their number, unless stated.

### Methodology change (2026-12-10)

After grading feedback that Table 2's SSIM looked too low for its PSNR, the denoisers' PSNR moved from linear RGB to the display image (color matrix and sRGB curve), the same image SSIM and LPIPS are computed on.
On linear RGB the peak of 1 is saturation, and the bookshelf sits at 1 to 10% of it, so a dark scene's linear PSNR reads 11 to 18 dB higher than on the image a viewer sees, while SSIM compares the error with the local detail of the display image.

- **Changed:** PSNR in Table 2 and Figure 3 of the report, the evaluation table below, the int8 cost, `results2.json` (denoising), notebook items 8 and 13, `tools/figures/denoise_figures.py`, `tools/quantize_int8.py` and `tools/reproduce_crops.py`.
- **Retuned:** non-local means' strength h is now chosen by display-image PSNR as well, so tuning and scoring agree. That changed it at ISO 100 (after demosaicing 5.6 to 4 times the noise, before 2 to 0.7) and at ISO 6399 before demosaicing (1.4 to 2), which updated the stage ablation's ISO 100 column and its ISO 6399 "before demosaicing" row (already scored on the display image), Figure 2 of the report and `tools/demo.py`.
- **Unchanged:** SSIM and LPIPS (already on the display image; they move only where h moved), the networks, the timing, the detector results, and which method wins at each ISO. Demosaicing (item 7) stays on linear RGB against its own linear reference, and item 12's synthetic check stays on single Bayer planes, which have no display image.
- **Linear values** as submitted: Table 2's PSNR was 46.45 / 52.64 / 52.20 dB (noisy / non-local means / DnCNN) at ISO 100, 40.44 / 49.68 / 48.57 at ISO 798 and 26.68 / 33.67 / 38.37 at ISO 6399. The check that produced the new values, reproducing the submitted SSIM, LPIPS and linear PSNR exactly first, was kept locally and is not part of this repository.

### Ground truth

- **Denoising reference.** The first 16 frames of each bookshelf burst are aligned to frame 1 by Hann-windowed phase correlation, as in HW7, but in 256 x 256 tiles: the shelf's upright is nearer the camera than the books and moved more as the phone crept (parallax). For scoring, frame 1 is compared with the average of frames 2 to 16, so its own noise is not in the reference. The noise in one frame comes from the difference of two aligned frames divided by sqrt 2, over four pairs; a 16-frame mean keeps a quarter of it: 0.65 +/- 0.06, 0.91 +/- 0.09 and 4.18 +/- 0.42 DN at ISO 100, 798 and 6399, so no method can score above 63, 61 and 47 dB against it (PSNR on linear RGB; the display-image ceiling is lower, by the same amount as the scores). A denoiser that halved one frame's noise would still leave twice the reference's noise, so the comparison measures the denoiser. In the two brightest ISO 100 bursts the standard deviation is about twice the MAD and frame differences still show faint letter outlines, so those references carry some misalignment as well as noise.
- **Demosaicing reference.** As in HW5: each 2 x 2 block of the averaged ISO 100, 1/15 s burst becomes one pixel (red site, mean of the two greens, blue site) and is re-mosaicked in RGGB. It covers 2048 x 1536 pixels, none within 2% of saturation; reading it back returns the reference exactly; its green noise is 0.46 DN.
- **Ablation target.** The 15-frame average sent through the full pipeline without denoising, scored on the final display image over 48 tiles.
- **Detector reference.** No version is ground truth, so the phone's own JPEG is: it is what a deployed detector would be given, and COCO is made of consumer JPEGs like it.

### Metrics

Every image is scaled to 0 to 1 before scoring. Each metric is computed on 512 x 512 tiles of the bookshelf, 16 pixels in from the tile edge (24 or 48 tiles, as each table states), and averaged; the uncertainty is the spread over tiles divided by the square root of their number.

- **PSNR, peak signal-to-noise ratio** (Bhandari, Kadambi and Raskar, Eq. 2.2; `isp/metrics.py`). For an image $I$ and ground truth $R$ with $N$ pixels and 3 channels,

  $$\mathrm{PSNR} = 10\log_{10}\frac{\mathrm{MAX}^2}{\mathrm{MSE}}, \qquad \mathrm{MSE} = \frac{1}{3N}\sum_{i=1}^{N}\sum_{c=1}^{3}\left(I_{i,c}-R_{i,c}\right)^2,$$

  with $\mathrm{MAX} = 1$. Higher is better; every 6 dB halves the RMS error. It weighs every pixel error the same, wherever it is and whatever it looks like. Computed on the display image (after the color matrix and sRGB curve), the same image SSIM and LPIPS see, for the denoisers and the stage ablation alike; demosaicing (item 7) is scored on linear RGB against its own reference. See *Methodology change* below.

- **SSIM, structural similarity** (Wang, Bovik, Sheikh and Simoncelli, IEEE Trans. Image Processing 13(4), 2004; `torchmetrics`). In each local window (Gaussian, 11 pixels, sigma 1.5) it compares the means $\mu$, standard deviations $\sigma$ and covariance $\sigma_{IR}$ of the two images:

  $$\mathrm{SSIM} = \frac{(2\mu_I\mu_R + C_1)(2\sigma_{IR} + C_2)}{(\mu_I^2 + \mu_R^2 + C_1)(\sigma_I^2 + \sigma_R^2 + C_2)}, \qquad C_1 = (0.01)^2,\ C_2 = (0.03)^2,$$

  averaged over windows and channels. 1 is identical, lower is worse. It rewards keeping brightness, contrast and structure (edges, texture) rather than matching each pixel. Computed on the display image (after the color matrix and sRGB curve), which is what it was designed for.

- **LPIPS, learned perceptual image patch similarity** (Zhang, Isola, Efros, Shechtman and Wang, CVPR 2018; `torchmetrics`, AlexNet). Both images go through a pretrained AlexNet; at each layer $l$ the features $\hat y^l$ are normalized per channel, their difference is weighted per channel by $w_l$, and the squared result is averaged over the image and summed over layers:

  $$\mathrm{LPIPS} = \sum_l \frac{1}{H_l W_l}\sum_{h,w}\left\lVert w_l \odot \left(\hat y^l_{I,hw} - \hat y^l_{R,hw}\right)\right\rVert_2^2 .$$

  The weights $w_l$ were fitted so that the distance agrees with human judgments of which of two distorted images looks closer to the original. 0 is identical, **lower is better**. It is the perceptual metric the assignment asks for. Computed on the display image.

- **IoU, intersection over union** (detector). For two boxes, the area of their overlap divided by the area of their union; two detections match when they have the same class and IoU of at least 0.5.

- **Agreement** (detector). For one scene, $2m / (n_1 + n_2)$, where $n_1$ and $n_2$ are the numbers of boxes found in the two images and $m$ the number matched one-to-one (greedy, highest confidence first). 1 means the same objects were found in both; 0 means none in common.

- **Mean confidence** (detector). The mean of the detector's score over all boxes above the 0.5 threshold, $\pm$ spread over boxes divided by the square root of their number.

### Classical pipeline (items 3 to 10)

- **Black level.** Project 1 measured it at ISO 45 only, so each burst uses the per-channel mean of 5 dark frames at its own ISO and shutter: 64.029 +/- 0.002 (ISO 100), 64.035 +/- 0.003 (ISO 798), 64.47 +/- 0.03 (ISO 6399), 64.75 +/- 0.02 DN (ISO 8980). At ISO 6399 that is 0.46 DN above the Project 1 value, about 6.5% of the averaged burst's median pixel, enough to tint the shadows blue once white balance multiplies blue by 2.6.
- **Defective pixels.** The lectures place defect correction before demosaicing but give no method. A site is hot if its dark-frame average is more than 6 sigma above its channel's median (sigma from the MAD, as in HW7) in both halves of the dark set; a site that repeats one value in all five frames at ISO 6399 or 8980 is stuck. The repeat test matters: of 3476 sites flagged in the ISO 798 average, only 119 are hot in both halves. Each is replaced by the mean of its 4 nearest same-color sites. Only 1 to 119 of 16 million sites are defective, and the maps barely overlap between ISOs. Checked against the astropy CCD guide's persistence and flat-field tests.
- **Lens shading.** As in HW4: the flat field (6 frames, paper over the lens, laptop screen behind) is divided by its central 10%, and each Bayer plane is divided by it. Red falls off faster (corners 0.30 of the center against 0.33). Project 1's flat field differs from it by a left-to-right tilt shared by all four planes, so the correction is uncertain by about +/- 10% near the corners. The flat is not smoothed, so its own noise (about 1% per site) is carried into every corrected image.
- **White balance before demosaicing.** Gains on the mosaic from the ColorChecker (mean of 3 charts, HW4): fluorescent g_R = 1.601 +/- 0.004, g_B = 2.577 +/- 0.002. Bilinear fills each channel from its own sites, so order cannot matter to it (equal to 1e-16). MHC corrects missing channels from the measured one, which assumes the channels move together (lecture 7 slide 14); before white balance blue is 1/2.6 of green on a gray surface. MHC scores 52.15 dB with white balance first and 47.28 dB with it last, 4.87 +/- 0.32 dB apart and better in all 48 tiles, against 0.6 dB in the lecture's simulation.
- **Demosaicing.** HW5's bilinear and MHC, after white balance, against the white-balanced reference away from a 4-pixel border: 49.34 +/- 1.49 and 52.15 +/- 1.28 dB (spread over 48 tiles / sqrt(48)); SSIM 0.9973 +/- 0.0005 and 0.9981 +/- 0.0003. MHC wins on the titles by up to 3.6 dB and loses on the dark wood by 1 to 10 dB, where it adds the reference's own noise.
- **Denoising (non-local means).** Each pixel becomes a weighted average of the pixels in a 21 x 21 window, weighted by how alike the 7 x 7 patches around them are. Written from scratch; agrees with OpenCV to within 1/20 of the noise. Run after demosaicing (the order the assignment lists) and before it on each Bayer plane; h tuned on 6 tiles of a 512 x 512 checkerboard and scored on the other 24. h is tuned on display-image PSNR: 4, 5.6 and 4 times the one-frame noise after demosaicing and 0.7, 2 and 2 times before it, at ISO 100, 798 and 6399. After demosaicing wins by 0.3 to 1.4 dB, but softens faint lettering; before it, MHC turns the leftover noise into colored dots.
- **Color and tone.** A 3 x 3 camera-to-XYZ matrix fitted under incandescent light (HW4; elements uncertain by 0.004 to 0.064), Bradford adaptation from the chart's D50 to sRGB's D65 (without it a gray (1,1,1) comes out (1.09, 0.96, 0.67), orange), the sRGB curve (lecture 7 demo). Slide 17's S-curve turns the bookshelf nearly black because it is centered on 0.5 and this scene's linear median is 0.016. Outdoors the matrix raised the mean Delta E00 from 3.77 to 8.17 in HW4.
- **Sharpening.** Unsharp mask, sigma 1.2 px, k 0.6 (lecture 1 demo).
- **Ablation.** One function with a switch per change, as the lecture 7 demo's `run_isp`. With the black level skipped, raw values are divided by 1023, as in the demo.
  - *Lecture 7's claim holds:* skipping the black level costs 28.16 +/- 0.41 dB at ISO 100, about 27 times what MHC gains over bilinear (1.06 +/- 0.18 dB), and leaves a purple haze because the 64 DN offset is multiplied by the blue gain of 2.58.
  - *The surprise is lens shading:* worth 9.44 +/- 0.80 dB at ISO 100, but at ISO 6399 the pipeline scores 1.18 +/- 0.17 dB higher without it, likely because the correction multiplies the corners by about 3 and their noise with them.
  - *The purple cast* in the final ISO 6399 panel of the report's stage figure is the real output: white balance multiplies blue by 2.58 and the color matrix was fitted under one lab illuminant, so the noisy, dim shadows come out blue-purple.

### Learned denoiser (items 11 to 14)

- **Noise model check.** Frame 1 minus the 15-frame reference, G1 sites, 20 brightness groups, MAD variance x 15/16, groups with more than 1% of sites clipped at 0 left out. The Project 1 model (K = 0.0702 DN/e, sigma_r = 7.09 e at ISO 45, gain scaled with ISO) fits ISO 100 but overpredicts the read noise 5.5 times at ISO 798 and 3.7 times at ISO 6399; dark frames agree with the fitted values.

  | ISO | Shot gain, Project 1 (DN/e) | fitted | Read noise, Project 1 (DN) | fitted | dark frames (MAD) |
  |---|---|---|---|---|---|
  | 100 | 0.156 | 0.193 | 1.11 | 0.80 | 1.05 |
  | 798 | 1.246 | 1.303 | 8.83 | 1.60 | 2.10 |
  | 6399 | 9.988 | 8.749 | 70.82 | 19.07 | 17.82 |

- **Training pairs.** Clean patches from the 10 base-ISO scenes (never the bookshelf; the night scene left out), black level and defects corrected, each Bayer plane averaged over 2 x 2 blocks to halve its noise; one scene held out. Each patch is scaled by an exposure drawn log-uniformly from 0.05 to 1. Poisson-Gaussian noise at ISO 100, 798 and 6399: 4000 patches of 64 x 64 at each, 12000 pairs, made once with each noise model.
- **Model.** Lecture 11's SmallDnCNN (six 3 x 3 convolutions of 32 channels, 37,601 parameters, predicts the noise), one per noise model, blind to ISO, on single Bayer planes before demosaicing. L2 loss, Adam 1e-3, 8000 steps of 32 patches; 39 and 63 minutes on the laptop CPU.
- **Evaluation.** Item 8's pairs and tiles; PSNR, SSIM and LPIPS (AlexNet, `torchmetrics`) all on the display image. Both networks, PSNR (dB) / SSIM / LPIPS over 24 tiles:

  | | ISO 100 | ISO 798 | ISO 6399 |
  |---|---|---|---|
  | Noisy input | 31.21 / 0.695 / 0.329 | 23.73 / 0.289 / 0.416 | 15.24 / 0.063 / 0.400 |
  | Non-local means (after demosaicing) | 38.74 / 0.939 / 0.179 | 31.03 / 0.770 / 0.491 | 19.04 / 0.271 / 0.839 |
  | Non-local means (before demosaicing) | 37.39 / 0.927 / 0.147 | 29.63 / 0.759 / 0.495 | 18.70 / 0.272 / 0.884 |
  | DnCNN, Project 1 noise model | 29.68 / 0.759 / 0.196 | 26.21 / 0.526 / 0.485 | 20.42 / 0.246 / 0.662 |
  | DnCNN, fitted noise model | 36.05 / 0.906 / 0.138 | 29.28 / 0.709 / 0.287 | 21.63 / 0.268 / 0.580 |

  PSNR spread / sqrt(24) is 0.2 to 0.6 dB; SSIM and LPIPS spreads 0.003 to 0.04.
- **Noise mismatch.** The network trained on the Project 1 noise model, as the assignment describes, is 1.2 to 6.4 dB worse than the one trained on the fitted model at every ISO, and at ISO 100 it scores 1.5 dB below its own noisy input: it was trained on noise 5.5 and 3.7 times too large in read noise at ISO 798 and 6399, the case the assignment warns about (test noise not matching training noise).
- **Where the DnCNN loses to non-local means.** The fitted DnCNN trails non-local means by 2.69 +/- 0.22 dB at ISO 100 (no tile better) and 1.75 +/- 0.33 dB at ISO 798 (better on 4 of 24), and beats it by 2.59 +/- 0.23 dB at ISO 6399 (23 of 24 tiles). Diagnosis: (1) at low noise there is little left for the network to add, and non-local means, tuned on these same bursts, is already near the reference's noise floor; (2) the network denoises each Bayer plane separately, so the four planes keep different leftover errors that MHC turns into color, the same reason non-local means run on the Bayer planes loses most at ISO 798 (1.39 dB); (3) the network never saw the bookshelf, while non-local means' strength was tuned on it. LPIPS still prefers the DnCNN at ISO 100 and 798 (0.138 vs 0.179, 0.287 vs 0.491), because non-local means smooths fine texture.
- **Failure analysis.** What is in an output but not in the 15-frame average was invented; what is in the average but not the output was erased. Letter color is the mean of pixels darker than half the crop's median. The Project 1 network subtracts a near-constant 0.0012 at ISO 100 (the fitted one 0.0001), learned from training pairs whose large read noise was clipped at 0.

### Deployment (items 15 to 16)

- **ONNX.** The fitted network exported with free height and width (HW7 items 16 and 17), run with onnxruntime 1.31.1 on CPU; matches PyTorch to 3e-8 on a 512 x 512 crop. A frame is the four Bayer planes (2312 x 1736 each) run one after another. One warm-up run discarded, then 20 timed runs (5 for whole pipelines). An earlier timing under background load gave 10.2 +/- 1.6 s instead of 5.4 s.
- **int8.** onnxruntime static quantization (QDQ, defaults: int8 weights with one scale per layer, int8 activations, min-max calibration) on 48 noisy 256 x 256 patches of the held-out scene with the fitted noise. The calibrated input step is 0.00187 (1.8 DN). Also tried and not used (these two side experiments were scored on linear RGB before the methodology change and were not rerun): 4-bit weights (3.6 to 6.8 dB worse than float, and slower, since onnxruntime has no 4-bit convolution on CPU) and low-rank factorization of the middle layers without retraining (rank 16 costs 2.9 to 6.7 dB and gains at most 1.5x).
- **Phone gap.** The phone's own processing time was not measured. A bound: the Pixel 7a records 4K video (3840 x 2160, 8.3 megapixels) at 30 frames per second, so its ISP finishes a frame of half this size in under 33 ms; my DnCNN pipeline takes 10.5 s for a 16-megapixel frame, at least about 150 times longer per pixel (8.0 s with the int8 network). The gap: here every stage reads and writes the whole frame as 32- or 64-bit floats from Python, one stage after another, while the phone's ISP is dedicated silicon (lecture 7) that streams pixels through all its stages at once, in fixed point, from a few lines of buffer, with learned stages on a separate accelerator.

### Detector (items 17 to 18)

- torchvision's Faster R-CNN ResNet-50 FPN v2 (COCO_V1) at confidence 0.5, on all 11 scenes, each rotated upright by the JPEG's EXIF orientation.
- Both raw versions use gray-world white balance (Buchsbaum 1980): the DNG's as-shot white point is fixed per session and left the indoor scenes yellow; on indoor scenes gray world matches the chart's fluorescent gains to 1%.
- Agreement for a scene is 2m / (n1 + n2), where m boxes match one-to-one with the phone's (same class, IoU at least 0.5, greedy by score).
- The stage test adds denoising, the color matrix, the sRGB curve and sharpening to the minimal path one at a time, and compares each scene with the step before. Change in agreement with the phone, mean over the 10 scenes with any box +/- spread / sqrt(10), with scenes higher / lower / unchanged:

  | Stage added | Change in agreement | Higher / lower / same | Verdict |
  |---|---|---|---|
  | DnCNN denoising | -0.08 +/- 0.08 | 3 / 4 / 3 | neutral |
  | Color matrix | -0.15 +/- 0.10 | 2 / 8 / 0 | hurts |
  | sRGB curve | +0.06 +/- 0.03 | 6 / 1 / 3 | helps a little |
  | Unsharp mask | 0.00 +/- 0.02 | 1 / 3 / 6 | neutral |
  | All four (my pipeline) | -0.17 +/- 0.06 | 1 / 8 / 1 | hurts |

  The data supports lecture 7's claim that a machine wants a different pipeline than a person: my pipeline, built for display, agrees with the phone less than the minimal raw path does (0.49 +/- 0.08 against 0.66 +/- 0.07), mostly because of the color matrix, which was fitted under one lab illuminant and oversaturates the outdoor scenes. The tone curve probably helps because COCO's training images are gamma-encoded JPEGs. Mean confidence moves by less than its spread at every step. Easy scenes are indoor COCO objects (books, laptop, cup: agreement 0.75 to 0.81 for my pipeline); hard ones are the outdoor plants, the backlit skeleton (0 to 0.40) and the ISO 8980 night scene.
- **Tampering.** The cup scene (`IMG_20261116_154421`) from my pipeline was perturbed with the projected gradient descent attack of Madry et al. 2018: starting from the clean image, 10 steps of 0.5/255 along the sign of the gradient of the detector's training loss (with the clean detections as targets), each step clipped back to within ±2/255 of the original and to 0 to 1. The detector's training mode samples its region proposals at random, so the script fixes the seed (`torch.manual_seed(0)`) to give the same result every run. The result differs from the clean image by at most 2/255 per pixel (PSNR 52.8 dB) and the detector goes from 5 objects (cup, chair, dining table, two more chairs at 0.65) to 13 (five "people", a dog, a cat, an umbrella, a bench, two books, a chair and the cup; the table is lost). Random ±2/255 noise of the same amplitude (PSNR 42.1 dB) only moved the borderline detections: one 0.65 chair fell below the threshold and the table dropped from 0.92 to 0.70. Two earlier unseeded runs gave 14 and 27 objects.

  A. Madry, A. Makelov, L. Schmidt, D. Tsipras and A. Vladu, "Towards Deep Learning Models Resistant to Adversarial Attacks," International Conference on Learning Representations (ICLR), 2018. https://arxiv.org/abs/1706.06083

## Captures

All raw files are DNG, Bayer RGGB, 10 bit (black level 64 DN, saturation 1023 DN, measured in Project 1), 4624 x 3472, shot with Open Camera. The full set is not in this repository (each DNG is 32 MB); `data/` holds the crop the tests and reproduction run on.

Each burst is the same bookshelf (fine printed text, saturated book spines), with the phone held still and not touched between frames. Each dark set uses the same ISO and shutter as the burst it corrects, with the lens covered. Captured 2026-11-10 to 2026-11-16; `captures/manifest.csv` lists every file.

| Set | Folder | Frames | ISO | Shutter (s) | Notes |
|---|---|---|---|---|---|
| Burst | `burst_iso100_1-100s` | 20 | 100 | 1/100 | dim; noise from few photons |
| Burst | `burst_iso100_1-15s` | 20 | 100 | 1/15 | no clipping; demosaicing reference |
| Burst | `burst_iso100_0.5s` | 20 | 100 | 1/2 | about 10% of green sites clipped (white and yellow spines); one frame slightly blurred |
| Burst | `burst_iso798_1-15s` | 20 | 798 | 1/15 | scene dimmed about 10x; no clipping |
| Burst | `burst_iso6399_1-100s` | 20 | 6399 | 1/100 | scene dimmed about 10x; no clipping; visibly noisy |
| Dark | `dark_iso100_0.5s` | 5 | 100 | 1/2 | lens covered |
| Dark | `dark_iso798_1-15s` | 5 | 798 | 1/15 | lens covered |
| Dark | `dark_iso6399_1-100s` | 5 | 6399 | 1/100 | lens covered |
| Dark | `dark_iso8980_1-60s` | 5 | 8980 | 1/60 | lens covered; matches the night scene |
| Flat field | `flat_1-10s` | 6 | 100 | 1/10 | paper diffuser taped over the lens, white laptop screen behind it |
| Detail | first frame of `burst_iso100_1-15s` | 1 | 100 | 1/15 | bookshelf |
| Scenes | `scenes` | 11 | 100 to 8980 | 1/200 to 1/10 | raw + phone JPEG from one shutter press: 4 outdoor daylight, 1 night (ISO 8980), 6 indoor |

`data/` holds two crops the tests and reproduction run on, each the first 16 frames of a burst, raw mosaic, rows 712 to 1223 and columns 2312 to 2823 (even offsets, so each starts on a red site), `uint16`, shape (16, 512, 512), about 8 MB:

- `burst_iso100_1-15s_crop.npy`: ISO 100, 1/15 s, low noise and nothing clipped;
- `burst_iso6399_1-100s_crop.npy`: ISO 6399, 1/100 s, the noisiest burst;
- `flat_planes_crop.npy`: the four Bayer planes of the normalized flat field over the same region, `float32`, shape (4, 256, 256), 1 MB.

They were made with:

```
python tools/make_burst_crop.py ../captures/burst_iso100_1-15s data/burst_iso100_1-15s_crop.npy
python tools/make_burst_crop.py ../captures/burst_iso6399_1-100s data/burst_iso6399_1-100s_crop.npy
python tools/make_flat_crop.py ../captures/derived/flat_planes.npy data/flat_planes_crop.npy
```

## Code

| File | What it does | From |
|---|---|---|
| `project2.ipynb` | the assignment worked item by item, with figures in `figures/` | |
| `isp/rawio.py` | load a DNG mosaic, check RGGB and the black level, scale to 0 to 1 with one black level or one per channel | HW7 item 1, Project 2 item 1 |
| `isp/burst.py` | phase-correlation shift with a Hann window; split a mosaic into its four Bayer planes and back; shift a plane | HW7 item 2 |
| `isp/tiles.py` | the same alignment in 256 x 256 tiles: tile grid, a shift per tile, shift each tile back | HW7 item 2 per tile, lecture 9 slide 35 |
| `isp/noise.py` | noise from the difference of two frames (standard deviation and MAD / 0.6745), and the fit sigma^2 = read + k * brightness | HW7 item 4 |
| `isp/metrics.py` | PSNR (Bhandari, Kadambi and Raskar, Eq. 2.2) | HW7 item 5 |
| `isp/bilinear.py`, `isp/mhc.py` | bilinear and Malvar-He-Cutler demosaicing | HW5 |
| `isp/dncnn.py` | the lecture 11 SmallDnCNN, training on random patches, denoising | HW7 items 6 to 10 |
| `isp/deploy.py` | ONNX export with free height and width, onnxruntime run and timing | HW7 items 16 and 17 |
| `isp/defects.py` | hot and stuck sites from dark frames; replace each by the mean of its 4 nearest same-color sites | Project 2 item 4 |
| `isp/pipeline.py` | black level, flat field, lens shading, white balance on the mosaic, color matrix with Bradford adaptation, sRGB and S tone curves, unsharp mask | HW4, lecture 7 demo, lecture 1 demo |
| `isp/nlm.py` | non-local means on RGB and on each Bayer plane | Buades, Coll and Morel 2005 |
| `isp/synth.py` | Poisson-Gaussian noise from the Project 1 or a fitted model, 2 x 2 binning | lecture 5, Project 1 |
| `tools/make_burst_crop.py` | the 512 x 512 burst crops in `data/` | |
| `tools/make_flat_crop.py` | the flat-field crop in `data/` | |
| `tools/reproduce_crops.py` | the denoising comparison and ONNX latency on the crops, run by `reproduce.sh` | |
| `tools/demo.py` | one raw file through the pipeline, with a report, stage timing and a saved PNG | |
| `reproduce.sh` | the one-command reproduction | Project 1's `reproduce.sh` |
| `results2.json` | every measured value with its uncertainty | assignment template |

## Tests

```
python -m pytest tests
```

The 36 tests, on synthetic data with known answers, check that both demosaicing methods reproduce a constant image (bilinear everywhere, MHC away from the 2-pixel border) and keep every measured sample; that alignment recovers a known shift, whole frame and per tile; that splitting a mosaic into Bayer planes and back is exact; that per-channel black subtraction maps each black level to 0 and saturation to 1 and clips; that the defect search finds a planted hot pixel and a stuck pixel and nothing else, and corrects them from same-color neighbors; that the flat field is 1 at the center and corrects itself; that white balance scales each site and clips; that non-local means keeps a constant image, reduces noise while keeping an edge, matches OpenCV, and keeps the Bayer planes apart; that the synthetic noise matches its model and the conversion gain scales with ISO; that Bradford adaptation takes D50 white to D65 white; that the tone curves have the right ends and order; that unsharp masking keeps a constant image; that both noise estimates and the noise model fit recover known values; that PSNR of a known error is right; and that the ONNX model matches PyTorch.
