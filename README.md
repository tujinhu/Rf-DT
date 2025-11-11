
# 🛰️ Digital Twin Platform for UAVs Based on RflySim

This repository provides the **implementation, training datasets, and UAV models** for a **digital twin-enhanced mapping UAV physical-virtual platform**.
Built upon the **RflySim** simulation environment, this platform enables **real–virtual synchronization**, **sensor-level dynamic modeling**, and **hybrid data-driven + physics-informed learning** for intelligent unmanned aerial systems.

---

## 📘 Overview

This project aims to establish a **virtual-real interactive digital twin framework** for UAVs, combining high-fidelity simulation with real flight data to achieve **virtual redundancy switching** in the event of UAV failure, thereby ensuring the safe operation of UAVs.

### ✨ Key Features

- **Digital-Twin-Driven Virtual Redundancy**: Seamlessly integrates physical UAVs with their digital twins to provide reliable virtual sensor outputs when real sensors fail.
- **Twin-Enhanced Evolutionary Mapping (TEEM)**: Leverages dynamic graph construction, guided evolution, and temporal reconstruction to align virtual and real sensor data and handle environmental uncertainties.
- **Real-Time Fault Compensation**: Supports closed-loop monitoring and automatic correction under sensor faults, noise disturbances, or data loss.
- **High-Fidelity Simulation Environment**: Built on UE5 with detailed UAV dynamics and sensor models, fully synchronized with physical UAV data streams.
- **Deep Learning Integration**: Employs deep learning to capture multi-sensor temporal and structural dependencies for accurate virtual redundancy

## 🔧 Installing RflySim 

> **Note:** > RflySim is a high-precision UAV simulation platform and development toolchain led by **Xunhua Dai (Central South University)** and developed by **Feisi Laboratory**.
> It supports hardware-in-loop simulation, multi-agent co-simulation, and digital twin synchronization.

* GitHub: [https://github.com/RflySim](https://github.com/RflySim)
* Official Website: [https://www.rflysim.com](https://www.rflysim.com)
* Download Website: [https://flyeval.com/docs/#/en/7_DownloadAndSupport/DownloadAndSupport](https://flyeval.com/docs/#/en/7_DownloadAndSupport/DownloadAndSupport)

```bibtex
[1] Dai X, Ke C, Quan Q, et al. RFlySim: Automatic test platform for UAV autopilot systems with FPGA-based hardware-in-the-loop simulations. Aerospace Science and Technology, 2021, 114: 106727.

[2] Dai X, Tu J, Quan Q. RflySim ToolChain: A Rapid Development and Validation Toolchain for Intelligent Unmanned Swarm Systems. Journal of Systems Engineering and Electronics, 2025, 36(4): 1077–1093.
```

---

## 📁 Repository Structure

```
├── data/.../                         # Real & simulated UAV datasets
│   ├── *_2_3.csv                     # Quadrotor takeoff flight data
│   ├── *_2_6.csv                     # Quadrotor hovering flight data
│   ├── raw*                          # Raw sensor logs
│   ├── sim*                          # High-fidelity simulation data from RflySim
│   └── sync*                         # Preprocessed and aligned data
│
│
├── src/
│   ├── model/                        # Simulink models of UAV twins
│   ├── control/                      # Real-time control scripts and co-simulation 
management
│   ├   ├──VirtualRedundancy/         # The control scripts for virtual redundancy include fully simulated virt-2-virt verification scripts and virt-2-real application scripts.
│   ├── network/                      # Neural network models and training scripts
│   │   └── MyAgent.ipynb             # End-to-end training & inference pipeline of TEEM
│
└── README.md                         # Project documentation

├── .../VirtualRedundancy             # Real & simulated UAV datasets
│   ├  ├── config                     # RflySim toolchain one-click startup script and test case configuration
│   ├  ├── utils                      # RflySim sdk
```

---

## 📊 Dataset Description

Each sample contains **9 sensor and kinematic features**, covering IMU, magnetometer, and position information.

| Feature                   | Description                                      |
| :------------------------ | :----------------------------------------------- |
| `gyro_rad[0-2]`           | Angular velocity (rad/s) along X/Y/Z axes        |
| `accelerometer_m_s2[0-2]` | Linear acceleration (m/s²) along X/Y/Z axes      |
| `magnetometer_ga[0-2]`    | Magnetic field strength (gauss) along X/Y/Z axes |
| `x, y, z`                 | Position coordinates (m)                         |

**Data types:**

* `*_2_3.csv` → Takeoff process flight data
* `*_2_6.csv` → Hovering process flight data
  Both are used for model training and validation after preprocessing and synchronization.

---

## ⚙️ Environment Setup

Dependencies:

```
numpy
scipy
pandas
tqdm
seaborn
networkx
matplotlib
scikit-learn
torch==1.13.1
torch_geometric==2.6.1
torch_sparse==0.6.18
torchvision==0.14.1
```

Configuration :

```yaml
model:
  name: TEEM
  input_dim: 3 / or other
  embedding_dim: 64
  node_num: 15
  window_size: 150
  num_prototypes: 1
  conv_kernel: 3
  num_layers_tcn: 2
  dilation_base: 3
  dropout: 0.1
  num_heads_edge: 2
  num_heads_graph: 4
  sigma: 0.5
  beta: 0.5
  alpha: 0.5
  prototype_lr: 0.85
  lambda_init: 0.5
  lambda_fit: 1.0
  hidden_dims: [64, 32]

train:
  batch_size: 8
  epochs: 100
  lr: 1e-3
  seed: 42
  device: cuda
```

---

## 💻 Training & Inference Pipeline

The complete **training and inference workflow** is implemented in:

> `src/network/MyAgent.ipynb`

It includes:

* ✅ **Data loading** (real + simulated UAV datasets)
* 🧹 **Preprocessing** (normalization, sequence slicing, feature clustering)
* 🧠 **Model training** (TEEM + optimizer setup)
* 📈 **Evaluation** (WD, GFD, MMD,KS)

---

## 🔬 Hardware Configuration

All experiments were conducted on the following system:

| Component | Specification                              |
| --------- | ------------------------------------------ |
| CPU       | 12th Gen Intel® Core™ i9-12900H (2.50 GHz) |
| GPU       | NVIDIA GeForce RTX 3060 Laptop GPU         |
| RAM       | 32 GB DDR5                                 |
| OS        | Windows 11                                 |

The training on this setup typically takes **≈2 hours** for 250 epochs with a batch size of 4.

---

## 📫 Contact

**Author:** Tu Jinhu
**Affiliation:** Central South University, Feisi Laboratory
**Email:** [[tjhcsu@csu.edu.cn](tjhcsu@csu.edu.cn)]

