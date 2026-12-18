# UTKFace Age Regression

A PyTorch image-regression experiment that predicts a single continuous age value from a face image. The main deliverable is [`Age_Regression_UTKFace.ipynb`](Age_Regression_UTKFace.ipynb), saved with its run outputs.

## Dataset and source

The notebook downloads UTKFace at runtime from the public Kaggle dataset endpoint [`jangedoo/utkface-new`](https://www.kaggle.com/datasets/jangedoo/utkface-new). It extracts the original `UTKFace/` folder and reads the age from each image filename. The run recorded in this notebook found 23,708 cropped images with ages from 1 to 116 years. The dataset's original project page is [UTKFace](https://susanqq.github.io/UTKFace/), associated with Zhang, Song, and Qi, *Age Progression/Regression by Conditional Adversarial Autoencoder* (CVPR 2017).

The notebook does not bundle the raw dataset. The original UTKFace project states that the dataset is available for **non-commercial research purposes only** and that image copyright belongs to the original owners. The saved notebook outputs include a small number of example and test face images from the dataset; keep the dataset's terms and the original image owners' rights in mind when redistributing them.

## Model and changes from the reference

The model adapts the `Net` structure from the official [PyTorch CIFAR-10 classifier tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html): two convolution/max-pooling blocks followed by fully connected layers. The notebook changes it for age regression:

- The final layer outputs one value instead of ten class scores, with no softmax.
- The input is RGB 64×64, and the flattened feature size is computed from the convolution stack.
- The target age is standardised from the training split only; predictions are converted back to years for MAE.
- `MSELoss` replaces cross-entropy, and Adam (`lr=1e-3`) replaces SGD with momentum.
- Four controlled runs compare ReLU, LeakyReLU(0.1), SiLU, and a wider convolution stack. The same sampled data, split, seed, optimizer, and five-epoch budget are used.

## Experiment results

The notebook selects the model using validation MAE only. It evaluates the held-out test set once, after selection, for the winning run. Results below are the saved outputs from this notebook execution; training times depend on the runtime.

| Run | Change | Parameters | Train time | Validation MAE | Test MAE |
|---|---|---:|---:|---:|---:|
| E1 | Baseline, ReLU; conv 6→16, 5×5 | 337,721 | 10.6 s | 9.41 yr | Not evaluated |
| E2 | LeakyReLU(0.1); conv 6→16, 5×5 | 337,721 | 10.0 s | **9.09 yr (selected)** | **8.82 yr** |
| E3 | SiLU; conv 6→16, 5×5 | 337,721 | 10.2 s | 9.21 yr | Not evaluated |
| E4 | ReLU; conv 16→32, 3×3 | 768,097 | 17.9 s | 9.14 yr | Not evaluated |

The selected run's test MAE is 8.82 years. Its age-bucket MAE ranges from 5.59 years for ages 20–29 to 17.59 years for ages 60+, based on this fixed 900-image test split.

## Run in Google Colab

1. Open `Age_Regression_UTKFace.ipynb` in Google Colab (for example, download it and use **File → Upload notebook**, or use Colab's GitHub tab after this repository is published).
2. If needed, install the dependencies with `!pip install -r requirements.txt` from a notebook cell.
3. Run the notebook from top to bottom. It downloads UTKFace automatically; no Kaggle account, API key, or Google Drive mount is used by the notebook.
4. For a longer run, change `N_SAMPLES` from 6,000 to the full dataset size and increase `EPOCHS`; a GPU can reduce training time. The notebook's recorded metrics correspond to the saved 6,000-image, five-epoch CPU run, not to those optional changes.

The final cell writes `best_age_model.pth` in the current runtime. It is a generated output and is not required to reproduce the run.

## Limitations

- The experiment uses a seeded sample of 6,000 of the 23,708 available images, resized to 64×64, and only five epochs. It is a compact comparison, not a fully tuned model.
- UTKFace is imbalanced across ages; this run has much higher error for older age buckets. The age labels are estimates and may be noisy.
- The test result comes from one random split of this dataset. It does not establish performance on other populations, cameras, or settings.
- Face-based age estimates can be wrong and uneven across groups. This project is for learning and non-commercial research, not identity verification, eligibility decisions, surveillance, or other high-stakes use.
- The dataset's original project page limits use to non-commercial research and notes that images belong to their original owners. This repository contains the notebook and its saved outputs, not the raw dataset archive.

## Files

- `Age_Regression_UTKFace.ipynb` — notebook with saved outputs.
- `requirements.txt` — Python packages imported by the notebook.
- `.gitignore` — ignores Python/Jupyter temporary files, downloaded data, and generated weights.
