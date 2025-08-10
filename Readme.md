# Distripipe — A Python-based Distributed Machine Learning Pipeline with gRPC

## What This Project Is About

This project implements a distributed machine learning pipeline in Python that trains multiple deep learning models including MLP, CNN and LSTM. The training is performed on three popular image datasets:

MNIST (handwritten digits)

Fashion-MNIST (clothing images)

EMNIST (extended handwritten letters and digits)

The system uses a Coordinator-Worker architecture with gRPC communication and gradient synchronization via the AllReduce Ring algorithm for efficient distributed training.

## Use Case

The pipeline demonstrates how distributed training can be done across multiple machines or simulated GPU devices, which is useful in scenarios where data or compute resources are distributed — such as federated learning in healthcare or finance, where data privacy is critical.

## Components

- **Coordinator Server:** Manages worker registration, distributes tasks, aggregates gradients, and handles fault tolerance.
- **Worker Nodes:** Perform local training on assigned data, synchronize gradients via Ring AllReduce, and report metrics.
- **Training Client:** Initiates training, loads data, and monitors progress.

## How to Clone

1. **Clone the repo**
```bash
git clone https://github.com/yourusername/python-distributed-ml-pipeline.git
cd python-distributed-ml-pipeline
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the Servers**
```bash
python Device_run.py
python Coordinator_run.py
```

3. **Run the Client**
```bash
python client.py
```
