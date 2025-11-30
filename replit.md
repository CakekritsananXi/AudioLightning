# PyTorch Lightning Audio Classification Pipeline

A complete PyTorch Lightning-based training pipeline for audio classification with a modular agent architecture and Streamlit-based monitoring interface.

## Overview

This project implements a structured machine learning workflow for training models on audio data. It features a modular agent system that handles different aspects of the ML pipeline:

- **Data Agent**: Audio preprocessing, feature extraction, and data splitting
- **Model Agent**: Dynamic CNN architecture building and checkpoint management
- **Training Agent**: PyTorch Lightning trainer orchestration with callbacks
- **Evaluation Agent**: Metrics computation and visualization

## Project Structure

```
.
├── app.py                    # Main Streamlit application
├── agents/                   # Agent modules
│   ├── __init__.py
│   ├── state.py             # Pipeline state management with Pydantic
│   ├── data_agent.py        # Data preprocessing and augmentation
│   ├── model_agent.py       # Model architecture and checkpoints
│   ├── training_agent.py    # Training orchestration
│   └── evaluation_agent.py  # Metrics and visualization
├── checkpoints/             # Model checkpoints directory
├── sample_audio/            # Sample audio data directory
└── .streamlit/
    └── config.toml          # Streamlit configuration
```

## Features

### Core Features
- Audio file upload and preprocessing with waveform visualization
- Mel-spectrogram feature extraction with configurable parameters
- PyTorch Lightning CNN model with customizable architecture
- Real-time training progress tracking and loss visualization
- Validation metrics dashboard (accuracy, precision, recall, F1)
- Model checkpoint save/load functionality
- Model export to TorchScript and ONNX formats
- Single audio file prediction interface

### Agent System
- **Data Agent**: Handles audio loading, transformation, augmentation, and dataset splitting
- **Model Agent**: Builds CNN architecture, manages checkpoints, exports models
- **Training Agent**: Configures PyTorch Lightning Trainer with callbacks
- **Evaluation Agent**: Computes metrics, generates confusion matrices, visualizations

## Usage

1. **Generate or Upload Data**: Use the Data tab to generate synthetic audio data or upload your own audio files
2. **Configure Model**: Adjust model architecture parameters in the Model tab
3. **Build Model**: Click "Build Model" to create the CNN architecture
4. **Prepare Data Loaders**: Click "Prepare Data Loaders" to split data into train/val/test sets
5. **Train**: Configure training parameters and start training
6. **Evaluate**: Run evaluation to see detailed metrics and confusion matrix
7. **Export**: Export trained model to TorchScript or ONNX format

## Technical Stack

- **PyTorch Lightning**: Training framework
- **torchaudio**: Audio loading and transformations
- **librosa**: Audio feature extraction
- **Streamlit**: Web interface
- **Plotly**: Interactive visualizations
- **scikit-learn**: Evaluation metrics
- **Pydantic**: State management

## Style Guide

- Primary Color: #FF6B35 (PyTorch Orange)
- Secondary Color: #4A90E2 (Lightning Blue)
- Background: #F8F9FA (Light Grey)
- Text: #212529 (Dark)
- Success: #28A745 (Green)
- Fonts: JetBrains Mono, Fira Code

## Recent Changes

- 2024: Initial implementation with modular agent architecture
- Added synthetic data generation for testing
- Implemented Mel-spectrogram feature extraction pipeline
- Created PyTorch Lightning CNN classifier
- Built Streamlit dashboard with real-time training visualization
- Added model export functionality (TorchScript, ONNX)
