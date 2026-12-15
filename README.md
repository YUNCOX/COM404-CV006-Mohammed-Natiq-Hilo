# Describable textures with multi-scale LBP

**Mohammed Natiq Hilo** · CV-006 · COM404 Computer Vision · Morning study<br>
Al-Farabi University · Department of Computer Engineering · 2026–2027

An image search tool needs words like *cracked*, *polka-dotted* and *striped* to index photos.
This experiment predicts one of ten texture labels from a grayscale image.
The metric is top-1 accuracy on the 400 held-out images of DTD split 1.

**Result** · The multi-scale 2 × 2 grid achieved **64.00%** test accuracy
(256/400), up 6.25 percentage points from the single-radius global baseline.

[Project report (PDF)](report/report.pdf) · [Run the experiment](#reproduce-the-experiment) ·
[LBP walkthrough](#how-one-image-becomes-708-features) ·
[Full results](#results) · [Single-image demo](#single-image-demo)

![True labels and predictions for the three strongest classes and two honeycomb errors](results/examples.png)

## Data

The [Describable Textures Dataset (DTD)](https://www.robots.ox.ac.uk/~vgg/data/dtd/)
contains 5,640 photographs across 47 classes. This project uses 1,200 images, with
40 training, 40 validation and 40 test images per class from the official
`train1.txt`, `val1.txt` and `test1.txt` lists. The chosen labels cover regular patterns,
irregular surfaces and directional textures.

The classes are **bubbly**, **chequered**, **cracked**, **fibrous**, **honeycombed**,
**knitted**, **marbled**, **polka-dotted**, **striped** and **zigzagged**.

**Split integrity.** A preliminary run used *dotted*. A pixel audit found 16 duplicate
pairs in that class, including six test images with copies in training or validation.
Replacing that class with *polka-dotted* kept the official lists intact for the ten
selected classes. The comparison settings stayed fixed. Preparation checks both
filenames and SHA-256 hashes of all 1,200 grayscale crops before model training.

## Reproduce the experiment

Use Git and Python 3.12. From PowerShell in a new directory, run

```powershell
git clone https://github.com/YUNCOX/COM404-CV006-Mohammed-Natiq-Hilo.git
cd COM404-CV006-Mohammed-Natiq-Hilo
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.download
.\.venv\Scripts\python.exe -m src.prepare_data
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m src.compare_grids
```

On Linux or macOS, use `python3.12 -m venv .venv` and replace
`.\.venv\Scripts\python.exe` with `.venv/bin/python`. Run commands from the repository root.
The downloader verifies the 625 MB Oxford archive and extracts the required images and lists.
If you already have the archive, place it at `data/dtd-r1.0.1.tar.gz` before running
`data.download`. The archive, extracted files and local feature cache are ignored by Git.

### Troubleshooting

Run the recovery command from the repository root, then retry the failed step.

| Problem | PowerShell command |
|---|---|
| Cannot read a split list or DTD image | `.\.venv\Scripts\python.exe -m data.download` |
| Missing or damaged feature cache in `cache/` | `.\.venv\Scripts\python.exe -m src.prepare_data` |

The downloader reuses a verified archive. For a personal photo passed to
`src.predict`, check the file path and make sure the image opens locally.

## Method

CV-006 draws on COM404 lectures 7, 9 and 11. Local binary patterns turn pixels
into texture features, PCA reduces their dimension, and the SVM assigns a label.

1. [Prepare the images](src/prepare_data.py). Verify 40 examples per class per set
   and reject duplicate paths. Convert to grayscale and resize the largest centred
   square to 256 × 256 pixels using bilinear interpolation.
2. [Compute LBP](src/features.py). Compare a pixel with eight neighbours on each of
   three circles of radius 1, 2 and 3 pixels. Ignore a border of width R. The
   `nri_uniform` (u2) mapping preserves orientation, which can help distinguish
   directional patterns. There are 8 × 7 runs of consecutive ones, two constant
   codes and one shared bin for all other codes, giving **59 bins**.
3. Count codes over the full valid map or separately over four quadrants in reading
   order. Take square roots of relative frequencies per region. Concatenate across
   regions and radii. The vector length is **59 × regions × radii**. Global R = 1
   is the baseline. Testing every single radius makes the effect of combining them visible.
4. [Train and validate](src/train.py). Each [pipeline](src/model.py) fits PCA
   retaining at least 95% of training variance, then an RBF SVM with `gamma="scale"`.
   Select C from 1, 10 and 100 by validation accuracy, preferring lower C on ties.
   Select the descriptor on validation accuracy, preferring shorter vectors and
   then the first radius in the listed order. The seed is 404. PCA uses full SVD.
5. [Evaluate](src/evaluate.py). Refit each chosen configuration, including PCA,
   on training plus validation (800 photos). Score all eight on the same 400 test
   images. Only the validation choice determines the model used for example predictions.

Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` for the unit tests.
They work without the dataset.

### How one image becomes 708 features

After `data.download`, run `.\.venv\Scripts\python.exe -m src.lbp_demo` to rebuild
this figure from `zigzagged_0088.jpg` in the official training set. It uses the
same [feature code](src/features.py) as the experiment and needs no training.

![Zigzag crop, three LBP maps, numbered quadrants and the 59 bins for the top-left quadrant at radius 3](results/lbp_demo.png)

Follow one orange pixel. Each neighbour at least as bright as the centre gives a
1, and each darker neighbour gives a 0. If the eight bits change more than twice
around the circle, including the step back to the first bit, the pattern goes
into bin 58. On this crop, the share of these patterns rises from 14.5% at
radius 1 to 47.4% at radius 3.

At radius 3, removing three pixels from each edge leaves a 250 × 250 map.
The top-left cell contains 125 × 125 centres. Of these, 7,618 fall into bin 58,
so the orange bar is `√(7,618 / 15,625) ≈ 0.698`. Reading the cells left to right,
top to bottom at each radius gives **3 radii × 4 cells × 59 bins = 708 features**
before PCA.

## Results

The two layouts use the same grayscale inputs, neighbour count, PCA variance
threshold and SVM search. Length counts the LBP bins before PCA. The PCs column
gives the number of components left after refitting on 800 images.

| Layout | Radii (px) | Length | PCs | C | Validation | Correct / 400 | Test |
|---|---|---:|---:|---:|---:|---:|---:|
| Global | 1 | 59 | 14 | 10 | 52.50% | 231 | 57.75% |
| Global | 2 | 59 | 16 | 10 | 53.00% | 246 | 61.50% |
| Global | 3 | 59 | 17 | 100 | 54.00% | 226 | 56.50% |
| Global | 1, 2, 3 | 177 | 22 | 10 | 57.25% | 248 | 62.00% |
| 2 × 2 grid | 1 | 236 | 32 | 10 | 53.75% | 247 | 61.75% |
| 2 × 2 grid | 2 | 236 | 41 | 10 | 55.25% | 252 | 63.00% |
| 2 × 2 grid | 3 | 236 | 47 | 100 | 55.50% | 247 | 61.75% |
| **2 × 2 grid** | **1, 2, 3** | **708** | **57** | **100** | **61.75%** | **256** | **64.00%** |

![Test accuracy at each radius and with all three combined](results/accuracy.png)

Keeping four regions added eight correct predictions over the global multi-scale
histogram. Compared with the R = 2 grid, the multi-scale grid corrected 22 errors
but missed 18 photos that R = 2 got right. The net gain was four correct predictions
for a threefold increase in descriptor length. Another split could change this ranking.

**Class recall.** Cracked, knitted and zigzagged tied at 30/40 (75%). The model
recognised 15/40 honeycombed photos (37.5%). It called nine *bubbly* and four
*polka-dotted*. The repeated light centres in the two errors above resemble small
circles. A radius of three pixels may miss the full outline of a hexagonal cell.
The [confusion matrix](results/confusion.png) shows the rest of the errors.

The [validation sweep](results/validation.csv) records all 24 fits. The
[metrics](results/metrics.csv) can be checked against [individual predictions](results/predictions.csv).
The [per-class counts](results/per_class.csv), [confusion table](results/confusion.csv)
and [example filenames](results/examples.csv) refer to the validation-selected grid.

### Which textures benefited from combining radii?

Run `.\.venv\Scripts\python.exe -m src.compare_grids` to rebuild the
[per-class grid comparison](results/grid_comparison.csv) from the saved predictions.
This step needs no image download or retraining. Each photo counts once under its true label.

Both grids were right on 234 photos and wrong on 126. Only the multi-scale grid
was right on 22, while only the radius-2 grid was right on 18. Subtracting the
second count from the first gives `net_correct`. For *fibrous*, five corrections
and two new mistakes gave a gain of three. For *bubbly*, one correction and three
new mistakes meant two fewer correct predictions.

### How much do similar photographs matter?

All 1,200 model inputs have distinct pixel hashes. Some photographs still look
almost identical at a smaller size. For example, the bee on a honeycomb in
`honeycombed_0136.jpg` also appears at a different resolution in
`honeycombed_0126.jpg`.

To repeat the extra check after preparing the images, run
`.\.venv\Scripts\python.exe -m src.check_overlap`. It compares 64 × 64 grayscale
previews of the full photos using Pearson correlation. At a threshold of 0.98,
[nine pairs](results/overlap.csv) span different sets. A high correlation can also
occur for two distinct regular patterns, so this is a sensitivity check.

The check keeps training intact, excludes three validation photos that matched
training, and sets aside five test photos that matched training or validation.
Repeating model selection on 397 validation images still picked the multi-scale
grid with C = 100. After refitting on 797 images it scored **251/395 (63.54%)**.
The [separate results](results/sensitivity.csv) leave the official split 1
comparison above unchanged.

## Single-image demo

After running the preparation and training commands, try a correct prediction
and a failure from the held-out set.

```powershell
.\.venv\Scripts\python.exe -m src.predict data/dtd/images/cracked/cracked_0004.jpg
.\.venv\Scripts\python.exe -m src.predict data/dtd/images/honeycombed/honeycombed_0084.jpg
```

The first returns `cracked`. The second returns `bubbly`. To try another photo,
replace the path. The classifier must choose one of the ten labels even for a
photo outside these categories. It refits from local training and validation
features each time, so no model download is needed.

## Sources

- M. Cimpoi, S. Maji, I. Kokkinos, S. Mohamed and A. Vedaldi.
  [Describing Textures in the Wild](https://www.robots.ox.ac.uk/~vgg/data/dtd/), CVPR 2014.
  Oxford provides the images and split lists for research. The archive stays local.
- [Torchvision DTD loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/dtd.py)
  for the Oxford download address and archive checksum.
- [scikit-image LBP](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.local_binary_pattern),
  [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
  and [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
  provide the numerical implementations.
- **AI assistance.** I used [OpenAI Codex](https://openai.com/codex/) to help
  implement and test the code, check the experimental results and prepare the project materials.
