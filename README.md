# IR Drop Heatmap Prediction using U-Net (Work in Progress)

## Overview

This project presents a data-driven approach to predict IR drop heatmaps directly from SPICE netlists using a convolutional neural network. The workflow converts circuit-level information into spatial feature maps and uses a U-Net model to learn IR drop behavior.

The goal is to provide a fast surrogate model for power integrity analysis without running full circuit simulations.

---

## Pipeline

### 1. Data Generation

SPICE netlists and corresponding voltage files are parsed to generate three feature maps:

* **Current Map**
  Captures spatial distribution of current sources.

* **PDN Density Map**
  Represents power grid topology using coarse metal density estimation.

* **Effective Distance Map**
  Models accessibility to voltage sources using inverse distance formulation.

These maps are generated at micron-scale resolution and serve as inputs to the model.

---

### 2. Model

A U-Net architecture is used for prediction:

* Encoder-decoder structure with skip connections
* Preserves spatial locality while capturing global context
* Outputs a single-channel IR drop map

---

### 3. Training

* Inputs: 3-channel feature maps (current, PDN, distance)
* Label: IR drop map
* Loss: Mean Squared Error
* All data resized to **128 × 128** for consistency
* Per-map normalization applied

---

### 4. Inference

Given a new SPICE netlist, the pipeline:

1. Generates feature maps
2. Feeds them into the trained model
3. Outputs a predicted IR drop heatmap

---

## Project Structure

```id="gzm2o8"
.
├── data_generation.py
├── training.py
├── inference.py
├── requirements.txt
├── README.md
```

---

## Installation

```id="kn5vtr"
pip install -r requirements.txt
```

---

## Usage

### 1. Generate Data

```id="m33k34"
python data_generation.py \
    -spice_netlist <spice_folder> \
    -voltage_file <voltage_folder> \
    -output <output_folder>
```

---

### 2. Train Model

```id="ztaxq3"
python training.py \
    -input <spice_folder> <voltage_folder> \
    -output <output_folder>
```

---

### 3. Run Inference

```id="a2kqmc"
python inference.py \
    -spice_file <spice_file> \
    -ml_model <model_path> \
    -output <output_folder>
```

---

## Important Note

The trained model file (`.pth`) has **not been included in this repository** due to size constraints.
You will need to train the model locally using the provided training pipeline.

---

## Current Limitations

* Model outputs are **normalized IR drop values**, not absolute voltages
* Predictions are generated at **128 × 128 resolution**
* Output heatmaps are visually consistent with expected IR drop trends, but the non-normalized values are currently off by a scaling factor
* Scaling back to physical units is under development
* Generalization across unseen layouts is still being evaluated

---

## Future Work

* Recover absolute IR drop values
* Improve feature engineering and normalization strategy
* Train with larger and more diverse datasets
* Add evaluation metrics and visualization tools

---

## Notes

This repository is a work in progress and serves as a foundation for exploring machine learning approaches to IR drop prediction in VLSI systems.
