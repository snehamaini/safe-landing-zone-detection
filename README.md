# Safe Landing Zone Detection

[![tests](https://github.com/snehamaini/safe-landing-zone-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/snehamaini/safe-landing-zone-detection/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A computer vision system that looks at a drone photo taken from above, labels every pixel as safe or hazardous, and picks the best place to land.

**Status:** in progress. The core model works and I'm actively adding to it. See the [roadmap](#roadmap) for what's coming next.

![results](results.png)

From left to right: the drone photo, the true labels, and my model's prediction (green is safe, red is hazard). The white circle is the landing spot it chose, sized to the clear space around it.

## Why I'm building this

If a drone loses GPS, runs low on battery or runs into trouble mid flight, it has to find a place to land by itself, often in seconds. I wanted to see how far I could get with just a downward facing camera and a model that understands what it's looking at. A spot can look fine at a glance and still be a roof, a pool or next to a person, so getting this right actually matters, and that's what keeps me working on it.

## Features

- **Pixel level safety map:** every pixel in the photo is classified as safe or hazard
- **Automatic landing spot:** finds the point with the most clear space around it, and refuses to land if nothing is safe
- **Measured on unseen data:** results come from a held out test set that was only used once, at the end
- **Two ways to run it:** a step by step Colab notebook with visuals, or clean Python scripts

## Results

Evaluated on 40 test images the model never saw during training:

| Metric | Score |
|---|---|
| Pixel accuracy | **94.1%** |
| Safe area IoU | **0.920** |
| Hazard IoU | 0.818 |
| Mean IoU | 0.869 |

About 68% of all pixels in the dataset are safe, so a model that called everything safe would already reach 68% accuracy. That's why I report IoU (how well the predicted area overlaps the real one) for each class and not just accuracy.

## How it works

### 1. Data
The [Semantic Drone Dataset](https://ivc.tugraz.at/research-project/semantic-drone-dataset/) from TU Graz: 400 high resolution (6000 x 4000) aerial photos of houses and yards, taken 5 to 30 m above ground, with every pixel labeled into one of 24 classes.

### 2. Relabeling to safe vs hazard
For landing, the only question that matters is "can I put the drone down here?", so I grouped the 24 classes into two:

| Safe | Hazard | Ignored |
|---|---|---|
| paved area, dirt, grass, gravel | water, rocks, pool, vegetation, roof, wall, window, door, fence, fence pole, person, dog, car, bicycle, tree, bald tree, AR marker, obstacle | unlabeled, conflicting |

Ignored pixels (0.3% of the data) are skipped in both training and scoring.

### 3. Preprocessing
Images are resized to 576 x 384 to fit on a GPU while keeping the same 3:2 shape. Masks use nearest neighbour resizing so labels never get blended into values that don't exist.

### 4. Model
A U-Net with a ResNet34 encoder pretrained on ImageNet (24.4M parameters). The encoder already knows how to recognize edges, textures and shapes, which matters a lot when there are only 320 training images.

### 5. Training
- 320 / 40 / 40 train, validation and test split with a fixed seed
- Cross entropy loss, Adam (learning rate 3e-4), cosine learning rate schedule
- 25 epochs, batch size 8, on a T4 GPU
- Random horizontal and vertical flips, since a top down photo still makes sense flipped
- The best checkpoint is chosen on validation safe IoU

### 6. Picking the landing spot
Safe pixels alone aren't enough, because a drone needs room around it. A distance transform measures how far every safe pixel is from the nearest hazard or the edge of the photo. The pixel with the largest distance becomes the landing spot, and that distance is the radius of clear space around it.

## Design decisions

- **Two classes instead of 24:** the drone doesn't need to know a car from a bicycle, only that it can't land on either. Fewer classes also means more examples per class.
- **The photo edge counts as unsafe:** anything outside the frame is unknown, so the landing spot is never pushed right to the edge of the image.
- **Test set used once:** all tuning happens on validation, so the test score is an honest estimate of how it does on new photos.

## Repository structure

```
safe-landing-zone-detection/
├── safe_landing_zone_detection.ipynb   full walkthrough with charts and visuals
├── src/
│   ├── data.py        download, relabel, resize and split the dataset
│   ├── model.py       U-Net with a pretrained ResNet34 encoder
│   ├── train.py       training loop, validation and final test scores
│   └── landing.py     landing spot selection and results.png
├── tests/
│   └── test_landing.py   unit tests for the landing spot logic
├── .github/workflows/
│   └── tests.yml      runs the tests on every push
├── results.png
├── requirements.txt
└── LICENSE
```

## Getting started

### Option 1: Google Colab (easiest)
1. Open `safe_landing_zone_detection.ipynb` in Google Colab
2. Go to **Runtime > Change runtime type** and pick **T4 GPU**
3. Run all cells. The dataset downloads automatically from Kaggle

### Option 2: Run the scripts
Requires Python 3.10+ and a GPU.

```
pip install -r requirements.txt

# train the model and print the test scores
python -m src.train --epochs 25

# pick landing spots on test photos and save results.png
python -m src.landing
```

Useful options: `--data` to use a dataset folder you already have, `--epochs`, `--batch` and `--lr` to change training.

### Running the tests
```
pip install pytest
pytest -q
```
The tests also run automatically on GitHub every time I push.

## Limitations

- Only 400 images, all suburban, at low altitude and in good weather
- Flatness is assumed from the label (grass, pavement), not measured, so a grassy hill would still look safe
- The landing radius is in pixels, not meters

## Roadmap

- [x] Safe vs hazard segmentation model
- [x] Landing spot selection
- [x] Split the notebook into reusable scripts
- [x] Unit tests and automatic testing on every push
- [ ] Robustness testing under blur, fog, snow and low light
- [ ] Confidence threshold, so it only lands where the model is sure
- [ ] Convert pixels to meters using altitude and camera info
- [ ] Slope check using depth or elevation data
- [ ] A smaller, faster model that could run onboard a drone

## Built with

Python · PyTorch · segmentation-models-pytorch · OpenCV · NumPy · SciPy · Matplotlib

## Author

**Sneha Maini**, third year Computer Science (AI & ML) at Carleton University

[Website](https://snehamaini.vercel.app) · [LinkedIn](https://www.linkedin.com/in/snehamaini) · [GitHub](https://github.com/snehamaini)

## License

[MIT](LICENSE)

## Acknowledgements

Semantic Drone Dataset, Institute of Computer Graphics and Vision, Graz University of Technology. Used for non commercial research and learning.
