# Photo Edit Detector

A Python project for analyzing photos for traces of image editing.

## Running application

1. Create python venv and install requirements from requirements.txt.
2. Run `python ./src/main.py` for GUI version, or `python ./src/main.py -f <image filepath>` for CLI version.

## GUI version screenshots

![preview1](/preview/Preview1.png)

![preview2](/preview/Preview2.png)

## Capabilities and limitations

### Frequency detector

- Resampling detection
- JPEG double quantization
- Splicing/cropping with shifted JPEG grids
- Localized blur/sharpness shifts

### Noise detector

- Localized smoothing and grain mismatch
- Cahnnel-assymetric noise
- Residual flat noise

### Histogram detector

- Strong image tone modifications
- Regionally mismatched composites

### Limitations

This application **DOES NOT**:

- Read image metadata
- Identify some uniform edits on whole image
- Identify if image is AI generated
- Give guarantee of analysis result

Even if image has suspiciousness score of 1.00, it does not mean image was computer edited.
It just means that based on tests provided above, there is a *high chance* of image being edited.
Same applies for suspiciousness score of 0.00.

--------

Created as part of project for university.
