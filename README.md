# Explainable AI Workshop: Brain-Tumor MRI Classification and Stress-Testing Explanations

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--50-ee4c2c.svg)](https://pytorch.org/)

> **A beautiful heat map is not evidence.**

A hands-on, end-to-end workshop on **explainable AI (XAI) for medical imaging**. It takes a ResNet-50 that classifies brain MRI slices (glioma, meningioma, pituitary tumor, no tumor), produces explanations with five attribution methods, and then does the part most tutorials skip: **testing whether those explanations can be trusted**.

The whole workshop is a single notebook, [`notebooks/xai-brain-mri-workshop.ipynb`](notebooks/xai-brain-mri-workshop.ipynb), designed for Kaggle. It runs top to bottom: no cell has to be completed and no line has to be edited.

## What you will learn

- **Audit the data before explaining the model**: class balance, original image sizes, near-duplicates between training and test sets (perceptual hashing), and whether non-anatomical features alone can predict the class.
- **Evaluate honestly**: accuracy with confidence intervals, per-class recall, calibration (reliability diagram and ECE), typical cases *and* randomly drawn cases.
- **Produce explanations with five methods** and see how their settings (layer, baseline, seed, normalization) change the picture.
- **Stress-test the maps** with cascading model randomization, deletion/insertion curves with random and center controls, and targeted versus random masking.
- **Investigate a hidden shortcut** in a second, equally accurate model, and confirm it by intervention rather than by staring at heat maps.
- **Avoid common implementation pitfalls** reproduced from a real notebook: inconsistent preprocessing, explaining a saturated probability instead of the logit, min-max normalization hiding the scale, LIME weights read as confidence, unstable class order.

| Explanation methods | Faithfulness and sanity tests |
| --- | --- |
| Grad-CAM, Integrated Gradients, Occlusion, LIME, GradientSHAP (plus Guided Backprop as a counter-example) | Cascading randomization (Spearman, SSIM), deletion/insertion curves, targeted vs random masking, LIME seed stability, agreement between methods |

## Preview

Figures below come from the reference run (Kaggle, T4 GPU). Part 5 is deliberately left out so that the investigation stays a surprise.

**Five methods, four typical cases.** Same images, same model, very different maps:

![Gallery: 4 typical cases x 5 methods](docs/images/fig_C_gallery.png)

**Does the map depend on the model?** Cascading randomization replaces the learned weights layer by layer, from the output to the input. A faithful explanation must change; one that does not describes the image rather than the model:

![Cascading randomization of model A](docs/images/fig_D1_randomization.png)

**Is the highlighted region really what the score depends on?** Deletion and insertion curves against random and center controls, then targeted versus random masking:

![Deletion and insertion curves](docs/images/fig_D2_deletion_insertion.png)

![Targeted versus random masking](docs/images/fig_D3_masking.png)

**Implementation pitfalls.** Explaining the saturated softmax probability instead of the logit changes both the scale and the shape of Grad-CAM:

![Grad-CAM on the logit versus on the probability](docs/images/fig_P2_logit_vs_prob.png)

## How each part is read

Every part ends with a "Reading" cell structured on three levels, which keeps the language honest:

| Level | Content |
| --- | --- |
| **Observe** | What the figure shows, without interpretation |
| **Interpret** | What this suggests about the model, in the conditional |
| **Conclude** | What can be claimed after a test, and its limit |

Numerical values depend on the run, so they are not hard-coded in the text. An **automatic reading** cell compares the values of your run with explicit thresholds and prints the corresponding findings.

## Notebook outline

| Part | Content | Cells |
| --- | --- | --- |
| 0 | Setup: path discovery, pinned installs, shared helpers, explanation toolbox | 0.1 – 0.3, C0 |
| 1 | The data, before the model: counts, mosaic, sizes, duplicates, accuracy with and without duplicates, shortcut check | A1 – A5, B1 |
| 2 | The model and its errors: confusion matrix, calibration, typical and random cases | B2 – B4 |
| 3 | Five explanations, same images: gallery, class, layer, baseline, seed, agreement | C1 – C6 |
| 4 | Stress-testing the maps: randomization, deletion/insertion, masking | D1 – D3 |
| 5 | The investigation: two equally accurate models | D4.1 – D4.5 |
| 6 | Implementation pitfalls collected from a real notebook | 6.1 – 6.6 |
| 7 | Summary: key values, publishable sentence, figure export | – |

## Getting started

### On Kaggle (recommended)

1. Upload `notebooks/xai-brain-mri-workshop.ipynb` to Kaggle (*Create > New Notebook > File > Import Notebook*).
2. *Add Input*: attach
   - [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Masoud Nickparvar), and
   - the companion dataset [**`xai-atelier-assets`**](https://www.kaggle.com/datasets/hamdiridha/xai-atelier-assets) (model weights and metadata, see [below](#companion-dataset)).
3. *Settings > Accelerator*: **GPU T4**. Enable Internet if possible: the notebook installs `grad-cam`, `captum`, `lime`, `ttach` and `imagehash` at pinned versions, without touching `torch`.
4. *Run All*. Expect roughly 10 minutes on a T4 GPU, installation included.

Without a GPU, the notebook switches to a **light mode** (reduced sampling budgets, a message is displayed). Figures are noisier but the reading is the same.

### Locally

```bash
git clone https://github.com/hamdi-ridha/xai-brain-mri-workshop.git
cd xai-brain-mri-workshop
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Point the notebook to the data and the assets (set these before launching Jupyter)
export XAI_TEST_DATA=/path/to/brain-tumor-mri-dataset   # folder containing Training/ and Testing/
export XAI_ASSETS_DIR=/path/to/xai-atelier-assets       # folder containing model_A_resnet50.pt, ...
export XAI_OUT_DIR=./outputs                            # optional: where demo_results.csv is written
export XAI_FIG_DIR=./figures                            # optional: where figures are saved

jupyter lab notebooks/xai-brain-mri-workshop.ipynb
```

Setting `XAI_TEST_MODE=1` shrinks every sample size so that the whole notebook can be smoke-tested in a few minutes on a CPU. Results in that mode are not meaningful.

### Outputs

- `demo_results.csv`: the key values of the run (columns `key`, `value`, `description`) and a **publishable sentence** filled in automatically, written proportionately to the tests that were actually performed.
- `figures/`: every figure of the notebook saved at 300 dpi (on Kaggle: `/kaggle/working/figures/`).

## Data and assets

The dataset is **not** redistributed here. Download it from Kaggle; please refer to the dataset page for its license and attribution requirements. It merges three public sources, which is precisely why Part 1 looks for provenance shortcuts.

### Companion dataset

The notebook expects the following files in the [`xai-atelier-assets`](https://www.kaggle.com/datasets/hamdiridha/xai-atelier-assets) dataset on Kaggle (found automatically under `/kaggle/input`, or via `XAI_ASSETS_DIR`):

| File | Required | Content |
| --- | --- | --- |
| `model_A_resnet50.pt` | yes | `state_dict` of the sound ResNet-50 (4 classes) |
| `model_B_resnet50.pt` | yes | `state_dict` of the second ResNet-50, used in Part 5 |
| `split.csv` | yes | One row per image: `path`, `label`, `split` (`train`/`val`/`test`), `width`, `height`, `test_dup_of_train`, `phash` |
| `cas_types.csv` | yes | The four typical cases: `case_type`, `path`, `label`, `pred`, `prob` |
| `metrics_A.json`, `metrics_B.json` | no | Reference metrics from the preparation notebook, printed for cross-checking only |
| `requirements_atelier.txt` | no | Pinned versions to install (a default list is used otherwise) |
| `wheels/` | no | Offline wheels, used instead of Internet when present |

Both models share the same architecture (ResNet-50, 224 × 224 inputs, ImageNet normalization) and the same training recipe. Neither the class nor the cue involved in Part 5 is named before that part.

## Repository structure

```text
.
├── notebooks/
│   └── xai-brain-mri-workshop.ipynb   # the workshop (outputs cleared)
├── docs/
│   └── images/                        # figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

## Key takeaways

1. **The question before the method**: "what does the score depend on?" (Grad-CAM, Integrated Gradients) is not "what happens if this area is removed?" (occlusion, masking).
2. **Plausible is not faithful**: the sharpest map barely changes when the output layer is randomized.
3. **Test before concluding**: only an intervention on the input settles a hypothesis suggested by a map.
4. **Aggregate before generalizing**: randomly drawn cases, mean curves, mean maps per class.
5. **Check the chain**: same preprocessing, explained logit, scale and color bar, classes in index order.
6. **Name the limit**: settings, baseline, number of images, absence of clinical validation.

## Limitations and disclaimer

This is an educational resource built on a public dataset, **without clinical validation and without tumor masks**. No clinical conclusion can be drawn from it. Vocabulary matters: the model "relies on" regions and a map "assigns" values to them; no verb of perception or understanding applies to the model. The tests of Part 4 are necessary, not sufficient, and confer no clinical localization value.

## References

- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- Sundararajan, Taly, Yan (2017). *Axiomatic Attribution for Deep Networks*. ICML.
- Ribeiro, Singh, Guestrin (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier*. KDD.
- Lundberg, Lee (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- Springenberg et al. (2015). *Striving for Simplicity: The All Convolutional Net*. ICLR (workshop).
- Adebayo et al. (2018). *Sanity Checks for Saliency Maps*. NeurIPS.
- Petsiuk, Das, Saenko (2018). *RISE: Randomized Input Sampling for Explanation of Black-box Models*. BMVC.
- Rong, Leemann, Borisov, Kasneci (2022). *A Consistent and Efficient Evaluation Strategy for Attribution Methods*. ICML.

Libraries: [PyTorch](https://pytorch.org/), [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam), [Captum](https://captum.ai/), [LIME](https://github.com/marcotcr/lime), [imagehash](https://github.com/JohannesBuchner/imagehash).

## Author and license

Created by [Ridha El Hamdi](https://github.com/hamdi-ridha). Released under the [MIT License](LICENSE).
