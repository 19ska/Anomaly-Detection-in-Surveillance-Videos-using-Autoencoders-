# Anomaly Detection in Surveillance Videos using Autoencoders

A comparative study of three autoencoder architectures for unsupervised anomaly detection in surveillance footage.

## Models Compared
| Model | Description |
|-------|-------------|
| **ConvAE** | Convolutional Autoencoder — spatial feature learning |
| **ConvLSTMAE** | Convolutional LSTM Autoencoder — spatial + temporal modeling |
| **VAE** | Variational Autoencoder — probabilistic latent space |

## Dataset
[UCSD Anomaly Detection Dataset](http://www.svcl.ucsd.edu/projects/anomaly/dataset.html)
- **UCSDped1** — low density pedestrian scenes
- **UCSDped2** — high density pedestrian scenes
- Dataset not included in repo due to size (1.1GB) — download from link above and place in `UCSD_Anomaly_Dataset/`

## Project Structure

```
ML_project/
├── Models/                                    # Saved model weights (.pth)
├── ConvoAutoencoder.ipynb                     # CAE implementation
├── ConvoLSTMautoencoder.ipynb                 # ConvLSTM-AE implementation
├── VariationalAutoencoder.ipynb               # V-CAE implementation
└── COMPARATIVE ANALYSIS OF AUTOENCODER...pdf  # Full paper
```

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## How It Works
All models are trained on normal frames only. At inference, anomalies produce high reconstruction error since the model has never seen abnormal patterns — this error is used as the anomaly score.

## Paper
Full comparative analysis included in the repo as a PDF.

