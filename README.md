# Age and Gender Multitask CNN

A small CNN that looks at a face photo and answers two questions at
the same time: how old is this person, and is it male or female?

This is my fourth portfolio project. It is based on the CNN from my
Computer Vision and Pattern Recognition (CVPR) course assignment,
where the same model classified mango leaf diseases. I wanted to see
if the same simple structure could do two tasks at once instead of
one.

The web app version of this project is here: [age-gender-predictor](https://github.com/ArafatJamil254/age-gender-predictor)

**Live demo:** https://age-gender-predictor-arafat.streamlit.app/

## The idea, in simple words

In the assignment, the model was:

```
image -> 3 conv blocks -> flatten -> Linear 128 -> 5 class scores
```

Here I kept everything the same and only split the last layer into
two heads:

```
image -> 3 conv blocks -> flatten -> Linear 128 -> age head (1 number)
                                                -> gender head (2 scores)
```

Both heads read the same 128 features, so the convolutional part has
to learn features that are useful for both tasks. That is the whole
idea of multitask learning: one shared backbone, one head per task.

The two tasks are different types, so the losses are different too:

- **Gender** is classification, so it uses CrossEntropyLoss, same as
  the assignment.
- **Age** is regression (predicting a number), so it uses MSELoss.

The total loss is just the sum of the two. Age is divided by 100
before training, because MSE on raw ages (up to 116) gives huge
numbers at the start and would drown out the gender loss. To get
years back, multiply the prediction by 100.

## Dataset

[UTKFace](https://susanqq.github.io/UTKFace/) — about 23,700 aligned
face photos. The labels are inside the filename:

```
25_0_2_20170116174525125.jpg.chip.jpg
age_gender_ethnicity_timestamp
```

So this person is 25 years old, gender 0 (male). Gender 1 means
female. I do not use the ethnicity part. In my copy, ages run from
1 to 116 (average about 33), with 12,391 male and 11,317 female
photos, so the gender classes are roughly balanced.

The dataset is not in this repo. Download the aligned and cropped
faces from the UTKFace page and put the images in `data/UTKFace/`,
so the paths look like `data/UTKFace/25_0_2_....jpg.chip.jpg`.

## Step 1 — structure and data loading

- `model/model.py` — `MultiTaskCNN`. Same conv layers and shared
  fully connected layer as my assignment, with `age_head` and
  `gender_head` added at the end. About 319k parameters.
- `model/dataset.py` — reads age and gender from the filename, skips
  files whose names do not follow the format, and uses the same
  transforms as the assignment (resize to 64x64, flip/rotate/colour
  jitter for training).
- `train.py` — same style as the assignment notebook: `train_epoch`
  and `validate_epoch` functions and a simple epoch loop. It prints
  loss, gender accuracy, and age error (MAE, in years). Data is
  split 85% train / 15% validation.
- `scripts/check.py` — quick checks: filename parsing, model output
  shapes, and one real sample's labels.

So far I have only done a smoke test to prove the pipeline works:
2 epochs on a 3,200-image subset on CPU. Gender accuracy went from
62.7% to 73.1% on validation and age MAE from 15.1 to 13.7 years.
That is not a final result, it just shows the model is learning
both tasks.

## Step 2 — full training notebook for Colab

`Age_Gender_Multitask_CNN_Assignment.ipynb` is the complete notebook,
written in the same style as my CVPR assignment notebook: dataset,
data preparation, model, training, curves, test results with a
confusion matrix and age scatter plot, example predictions, worst
age mistakes, feature maps, and result analysis. It trains for 30
epochs on a 70/15/15 train/validation/test split and saves the
trained weights to `age_gender_cnn.pth` at the end.

The notebook is self-contained. It downloads UTKFace by itself if
the data folder is missing, so it can be opened in Google Colab and
run top to bottom. In Colab, first go to **Runtime → Change
runtime type** and select **GPU** so training is fast, then
**Runtime → Run all**. The code picks the GPU automatically when
one is available.

I ran the full notebook on Colab's T4 GPU (30 epochs, about
15 minutes). Test results on 3,557 held-out images:

- Gender accuracy: 90.36%
- Age MAE: 10.02 years (RMSE 12.94 years)
- Test loss: 0.2432

Gender is learned well for such a small CNN. Age is much harder —
being off by about 10 years on average is rough, which is expected
from a small from-scratch model on 64x64 images with no pretraining.

## How to run

```bash
pip install -r requirements.txt
python scripts/check.py
python train.py --subset 3200 --epochs 2   # quick smoke test
python train.py                            # full training, 30 epochs
```

## Honest limits

- This is a small CNN trained from scratch on 64x64 images, the same
  one from my coursework. Age prediction will be rough — even good
  models are usually off by several years, and mine will be worse.
- UTKFace labels come from the dataset creators and are not perfect.
  Some ages look wrong, and the dataset is not balanced across ages
  (most people are young adults), so predictions for children and
  old people will probably be worse.
- Gender here means the male/female label in the dataset, nothing
  more. The model just learns to match those labels.
- I have not tuned the loss weighting yet. If one task learns much
  faster than the other, I may need to weight them.

## TODO

- [x] Full training notebook with curves, example predictions,
  and worst age mistakes (Step 2)
- [x] Run it on Colab GPU and fill in the real test results
- [ ] Small demo app: upload a face photo, see predicted age and gender

## What I learned

- One backbone can serve two tasks if you split only the last layer
  into heads. The shared part learns features for both.
- Regression and classification need different losses, and their
  scales matter when you add them together. Dividing age by 100 was
  a small change that keeps both losses in a similar range.
- Labels do not always come in a CSV. Here they are inside the
  filename, so parsing carefully (and skipping bad names) is part of
  the data loading.
