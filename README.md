# Adaptive Guided Filtering for Infrared Image Nonuniformity Correction

A calibration-free, scene-based method to remove horizontal stripe noise from infrared focal plane array (IRFPA) images, implemented in Python.

Built during my internship at the Solid State Physics Laboratory (SSPL), DRDO, Delhi. The implementation is based on the 1D guided filtering approach by Li, Chen & Zhang (*Applied Sciences*, 2023).

## Results

| Before (stripe noise) | After (corrected) |
|---|---|
| ![before](images/before.png) | ![after](images/after.png) |

On synthetic test data, the method reduced stripe noise by about **96.5%**.

The test image is a clean gradient with per-row Gaussian gain/bias noise (variance = 0.02).

## Why this problem exists

Each detector in an infrared sensor responds slightly differently to the same amount of heat. This produces visible stripes across the image. Traditional fixes need a calibration step with a reference source. This method works on the image itself, with no calibration needed.

## How it works

1. A median filter removes salt-and-pepper noise first.
2. A 1D guided filter estimates the stripe pattern along the image.
3. Linear coefficients are computed and applied to correct each strip.

Core functions:
- `guided_filter_1d()`
- `correct_strip()`
- `compute_linear_coefficients()`
- `apply_correction()`

## My additions to the base method

- **Adaptive epsilon:** the regularisation parameter is set automatically as `eps_col = 5 × image variance`, instead of a fixed value.
- **Median filter pre-processing:** added to handle salt-and-pepper noise before the main correction.

## Installation

```bash
git clone https://github.com/likks19/infrared-nuc-guided-filter.git
cd infrared-nuc-guided-filter
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

A window opens where you can pick an image file, and the corrected image is shown/saved.

A ready-to-run Windows `.exe` is available under [Releases](https://github.com/likks19/infrared-nuc-guided-filter/releases).

## Tech stack

Python, NumPy, SciPy, OpenCV, Tkinter, PyInstaller

## Reference

Li, Chen & Zhang, *Applied Sciences*, 2023. 1D guided filtering for infrared scan image nonuniformity correction.

## Author

Likhita Gorantla, B.Tech CSE (Data Science), Amity University Uttar Pradesh