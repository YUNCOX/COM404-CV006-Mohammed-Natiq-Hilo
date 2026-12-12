# Describable textures with multi-scale LBP

**Mohammed Natiq Hilo** · CV-006 · COM404 Computer Vision · Morning study  
Al-Farabi University · Department of Computer Engineering · 2026–2027

An image search tool needs words like *cracked*, *dotted* and *striped* to index photos.
This experiment predicts one of ten texture labels from a grayscale image.
The metric is top-1 accuracy on the 400 held-out images of DTD split 1.

## Data

The [Describable Textures Dataset (DTD)](https://www.robots.ox.ac.uk/~vgg/data/dtd/)
contains 5,640 photographs across 47 classes. This project uses 1,200 images, with
40 training, 40 validation and 40 test images per class from the official
`train1.txt`, `val1.txt` and `test1.txt` lists. The chosen labels cover regular patterns,
irregular surfaces and directional textures.

| | | | | |
|---|---|---|---|---|
| bubbly | chequered | cracked | dotted | fibrous |
| honeycombed | knitted | marbled | striped | zigzagged |

## Sources and assistance

- M. Cimpoi, S. Maji, I. Kokkinos, S. Mohamed and A. Vedaldi.
  [Describing Textures in the Wild](https://www.robots.ox.ac.uk/~vgg/data/dtd/), CVPR 2014.
  Oxford provides the images and split lists for research. The archive stays local.
- [Torchvision DTD loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/dtd.py)
  for the Oxford download address and archive checksum.
- [scikit-image LBP](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.local_binary_pattern),
  [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
  and [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
  provide the numerical implementations.
- OpenAI Codex assisted with experimental design, programming, testing, interpreting
  the measured results, figures and writing the documentation and report.
