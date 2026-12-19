# DermaScan

A two-class skin lesion classifier: ResNet-18 fine-tuned on HAM10000, served by FastAPI,
with Grad-CAM over the last convolutional block and a single page in front of it.

It answers one question: does this dermoscopic image show a malignant lesion, yes or no.
It does not diagnose anything, and it has never seen a phone photo.

## Dataset

**HAM10000** - "Human Against Machine with 10000 training images" (Tschandl, Rosendahl and
Kittler, 2018). 10,015 dermoscopic images of pigmented skin lesions from two sources, with
metadata for 7,470 lesions.

- Paper: Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset, a large collection of
  multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018).
  https://doi.org/10.1038/sdata.2018.161
- Original release: https://doi.org/10.7910/DVN/DBW86T (Harvard Dataverse)
- The route this project uses: the Hugging Face mirror `marmal88/skin_cancer`, which serves the
  same images and metadata as parquet and needs no Kaggle account. `src/data.py` downloads it
  on first use and caches it.

The seven raw labels are folded into two answers in one constant, `DX_TO_BINARY` in
`src/data.py`:

| malignant (1) | benign (0) |
| --- | --- |
| melanoma, basal cell carcinoma, actinic keratoses | benign keratosis-like lesions, dermatofibroma, melanocytic nevi, vascular lesions |

The split is **by lesion**, 70/15/15, seeded. `src/data.py` asserts that no lesion id appears
in two splits, so the same lesion - which often has several images - can never be in both
train and test.

## Results

Every number below comes from one run of `notebook/DermaScan_HAM10000.ipynb` on a free Colab
GPU. The table is filled by that run; until it has been run, it holds no numbers.

| metric | value |
| --- | --- |
| accuracy | filled by the notebook run |
| precision | filled by the notebook run |
| recall | filled by the notebook run |
| F1 | filled by the notebook run |
| ROC-AUC | filled by the notebook run |
| threshold (tuned on validation) | filled by the notebook run |
| confusion matrix | filled by the notebook run |
| test images / lesions | filled by the notebook run |

## Run it

```bash
pip install -r requirements.txt

python -m src.train --epochs-frozen 2 --epochs-finetune 3   # writes checkpoints/dermascan.pt
uvicorn main:app --reload                                   # http://127.0.0.1:8000
python -m src.predict path/to/image.jpg                     # one image from the terminal
```

`POST /predict` takes a multipart `file` field and returns the answer, the score, the tuned
threshold, one sentence of explanation and the heat map as base64 PNG.

## Layout

```
main.py                      FastAPI: GET / and POST /predict
src/data.py                  download, label folding, group split, loaders
src/model.py                 ResNet-18 backbone, head, freeze stages, checkpoints
src/train.py                 two-stage training, validation, threshold tuning
src/predict.py               one-image prediction, Grad-CAM, test evaluation
notebook/                    the Colab notebook that produces the numbers above
static/                      the page: index.html, style.css, app.js
```

## How it works

- **Backbone.** ResNet-18 pretrained on ImageNet, final layer replaced with one logit.
- **Loss.** `BCEWithLogitsLoss` with `pos_weight` set from the training split, because only
  about one image in five is malignant.
- **Stage 1.** Backbone frozen, head trained at `1e-3`.
- **Stage 2.** Whole network unfrozen, AdamW at `1e-4`, weight decay `1e-4`.
- **Validation every epoch.** The best checkpoint is kept by validation ROC-AUC.
- **Threshold.** Swept 0.05-0.95 on the validation split only, maximising F1. The test split
  is scored once, at that threshold.
- **Grad-CAM.** Gradients of the score with respect to the last convolutional block, averaged
  over channels, ReLU, normalised, and blended over the image.

## Limits

- HAM10000 is dermoscopic images taken with a dermatoscope. A phone photo of a mole is a
  different kind of image, and this model was not trained on one. Scoring a phone photo gives
  an unreliable answer and the page does not pretend otherwise.
- The dataset is heavily imbalanced; accuracy alone flatters it, which is why recall, F1 and
  AUC are reported too.
- Benign keratosis and actinic keratosis are clinically awkward classes; folding them into
  benign and malignant is a simplification the original dataset does not make.
- This is a research demo. It is not a medical device and must not be used to decide whether
  to see a doctor.

## Licence

MIT, see `LICENSE`. The dataset keeps its own licence from the original release.
