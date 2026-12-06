# Staccato: recognising emotion in speech

[![Published at IEEE ICAST 2022](https://img.shields.io/badge/IEEE%20ICAST-2022-00629B.svg)](https://ieeexplore.ieee.org/document/10039580)

Staccato listens to a voice clip and predicts the emotion in it: angry, happy, sad, fearful, surprised, disgusted or neutral. It was our final-year project. We published the research behind it as **["An Algorithmic Approach to Audio Processing and Emotion Mapping"](https://ieeexplore.ieee.org/document/10039580)** at IEEE ICAST 2022.

We compared four deep-learning models on the same data. The best one, a parallel CNN with a Transformer encoder, reached **90% test accuracy** across seven emotions.

## Results

| Model | Input | Before augmentation | After augmentation | Gain |
| --- | --- | ---: | ---: | ---: |
| Multilayer perceptron | 180 averaged audio features | 71% | 77% | +6 |
| 1D-CNN | 180 averaged audio features | 81% | 86% | +5 |
| 2D-CNN | 128-band mel-spectrogram | 62% | 83% | +21 |
| **Parallel CNN + Transformer encoder** | **Mel-spectrogram** | 68% | **90%** | **+22** |

Accuracy is test accuracy across seven emotions, and the gain is in percentage points. Adding background noise to the training data (see below) improved every model, most of all the two that learn from the full spectrogram. The parallel CNN gained 22 percentage points, and it also reached its best accuracy in 70% fewer epochs.

## How it works

```mermaid
flowchart LR
    A["Voice clip"] --> B["Balance the data:<br/>240 clips per emotion"]
    B --> C["Split into train and test"]
    C --> D["Add white noise<br/>(15–30 dB SNR) to training clips"]
    D --> E1["180 features:<br/>MFCC + mel + chroma,<br/>averaged over time"]
    D --> E2["Mel-spectrogram<br/>128 × 563"]
    E1 --> M1["MLP"]
    E1 --> M2["1D-CNN"]
    E2 --> M3["2D-CNN"]
    E2 --> M4["Parallel CNN +<br/>Transformer"]
    M1 & M2 & M3 & M4 --> F["One of 7 emotions"]
```

### Data

We combined six public emotional-speech datasets, covering several languages and accents, so the models wouldn't learn one speaker's or one language's way of sounding angry:

| Dataset | What it adds |
| --- | --- |
| [RAVDESS](https://zenodo.org/record/1188976) | North American English actors, speech and song |
| [SAVEE](http://kahlan.eps.surrey.ac.uk/savee/) | British English, male speakers |
| [JL Corpus](https://www.kaggle.com/datasets/tli725/jl-corpus) | New Zealand English, with secondary emotions |
| [CaFE](https://zenodo.org/record/1478765) | Canadian French, recorded at 192 kHz |
| [EmoDB](http://emodb.bilderbar.info/) | German, recorded in an acoustic chamber |
| [MELD](https://affective-meld.github.io/) | Natural dialogue from the TV show *Friends* |

We also recorded clips of our own and of friends, to cover local accents. To keep the classes balanced, we used 240 clips for each emotion, because 240 is how many the rarest emotion has.

### Noise augmentation

The datasets are studio-clean, and real microphones aren't. For each training clip, we made new versions with additive white Gaussian noise at a signal-to-noise ratio of 15 to 30 dB. That gives the models more data, and the data sounds more like real life. Noise is added only after the train/test split, so no version of a test clip ever appears in training.

<img src="images/plots/Waveplot_MaleSad.png" alt="Original clip" width="48%"/> <img src="images/plots/Waveplot_MaleSadNoise.png" alt="The same clip with white noise added" width="48%"/>

### Features

All features are extracted with [librosa](https://librosa.org/):

- **For the MLP and the 1D-CNN:** 40 MFCCs, 128 mel bands and 12 chroma values. Each is averaged over time, giving a single vector of 180 numbers per clip.
- **For the 2D-CNN and the parallel CNN:** the full mel-spectrogram, 128 mel bands by 563 time steps. It's treated as an image, so the models can use methods developed for image recognition.

### Models

- **MLP.** A fully connected baseline on the 180 features.
- **1D-CNN.** `Conv1D(128)` with ReLU and dropout, then max-pooling, then a second `Conv1D(128)` with ReLU and dropout, and finally a dense layer with a 7-way softmax. It's small, about 100,000 parameters, and quick to train.
- **2D-CNN.** `Conv2D(32)`, max-pooling and `Conv2D(64)`, then dense layers. It runs on the spectrogram image and has about 150 times as many parameters as the 1D-CNN.
- **Parallel CNN + Transformer.** Two branches run side by side, and their outputs are joined for the final classification:
  - A stack of 2D convolutions learns local patterns in the spectrogram.
  - A 4-layer Transformer encoder looks at the whole clip at once, through multi-head self-attention.

  Emotion colours a whole utterance, not just one moment of it, so attention over every time step fits the problem better than a recurrent network that mostly links neighbouring steps.

```mermaid
flowchart LR
    I["Mel-spectrogram"] --> C1["Conv2D"] --> C2["Conv2D"] --> C3["Conv2D"] --> J["Concatenate"]
    I --> P["Max-pool"] --> T["Transformer encoder<br/>(4 layers)"] --> M["Mean over time"] --> J
    J --> L["Linear → 7 emotions"]
```

## The app

`src/app.py` is a [Streamlit](https://streamlit.io/) app. You upload a clip or record one in the browser, and it shows the predicted emotion as a polar chart. It can group emotions three ways: three groups (positive, neutral, negative), six emotions, or seven.

```sh
pip install -r requirements.txt
cd src && streamlit run app.py
```

## Repository layout

| Path | What's in it |
| --- | --- |
| `ser_mlp.ipynb` | Feature extraction and the MLP |
| `nn.ipynb`, `Models.ipynb` | The 1D-CNN models |
| `parallel_cnn.ipynb` | The parallel CNN + Transformer (PyTorch), with noise augmentation |
| `parallel_lstm.ipynb` | The same parallel model with an LSTM branch instead of the Transformer |
| `src/` | The Streamlit app |
| `models/` | Trained models used by the app |
| `loaded_data/` | Features already extracted from each dataset, as `.npy` files |

## Team

This is a team project, built together with [@mustankap](https://github.com/mustankap) and [@RUiNtheExtinct](https://github.com/RUiNtheExtinct). This repository is my fork. The original is [mustankap/staccato](https://github.com/mustankap/staccato).
