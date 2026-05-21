# NVIDIA DeepStream Traffic Collision Analytics System

## Overview

This project is a GPU-accelerated intelligent traffic collision analytics system built using NVIDIA DeepStream SDK and NVIDIA Metropolis components.

The system performs:

* Real-time vehicle detection
* Multi-object tracking
* Motion analytics
* Collision reasoning
* Traffic event analysis
* Output video rendering
* Collision logging

The pipeline is optimized for:

* Real-time GPU inference
* Smart city traffic monitoring
* CCTV-based traffic analytics
* Intelligent transportation systems

---

# Technologies Used

| Component                 | Technology                |
| ------------------------- | ------------------------- |
| Video Analytics Framework | NVIDIA DeepStream SDK 7.0 |
| Vehicle Detection         | TrafficCamNet             |
| Multi-Object Tracking     | NvDCF Tracker             |
| Inference Runtime         | TensorRT                  |
| GPU Acceleration          | CUDA                      |
| Video Processing          | GStreamer                 |
| Metadata Processing       | PyDS                      |
| Analytics Logic           | Python                    |
| Collision Intelligence    | Custom Collision Engine   |

---

# System Architecture

```text id="nv1"
Input Traffic Video
        ↓
DeepStream Pipeline
        ↓
TrafficCamNet Detection
        ↓
NvDCF Multi-Object Tracking
        ↓
Trajectory Engine
        ↓
Motion Analytics
        ↓
Collision Reasoning Engine
        ↓
Event Confirmation
        ↓
Output Video + Logs + Alerts
```

---

# Key Features

## Vehicle Detection

Uses NVIDIA TrafficCamNet for:

* Vehicle localization
* Multi-class traffic detection
* GPU-accelerated inference
* Real-time analytics

---

## Multi-Object Tracking

Uses NvDCF tracker for:

* Persistent vehicle IDs
* Motion continuity
* Trajectory generation
* Tracking stability

---

## Motion Analytics

The custom trajectory engine computes:

* Vehicle speed
* Direction
* Motion consistency
* Stability score
* Sudden stop detection
* Relative motion analysis

---

## Intelligent Collision Detection

The collision engine analyzes:

* Relative distance
* Motion convergence
* Sudden speed collapse
* Direction conflicts
* Parallel traffic suppression
* Temporal persistence
* Micro-impact scenarios

---

## Visualization & Outputs

The system generates:

* Annotated output video
* Vehicle overlays
* Collision logs
* Event metadata
* Collision screenshots

---

# Folder Structure

```text id="nv2"
phase1b_metropolis/
│
├── app/
│   ├── main.py
│   ├── trajectory_engine.py
│   └── collision_engine.py
│
├── configs/
│   └── tracker_config.yml
│
├── outputs/
│   ├── videos/
│   ├── logs/
│   └── screenshots/
│
├── sample_videos/
│
└── README.md
```

---

# Complete Setup Guide

# 1. System Requirements

## Hardware

* NVIDIA GPU
* CUDA-supported system
* Recommended 8GB+ VRAM

## Software

* Ubuntu 20.04 / 22.04
* Docker
* NVIDIA Drivers
* NVIDIA Container Toolkit

---

# 2. Verify GPU

```bash id="nv3"
nvidia-smi
```

Expected:

* GPU details visible
* CUDA version visible

---

# 3. Install Docker

```bash id="nv4"
apt update

apt install -y docker.io
```

Enable Docker:

```bash id="nv5"
systemctl start docker

systemctl enable docker
```

Verify:

```bash id="nv6"
docker --version
```

---

# 4. Install NVIDIA Container Toolkit

```bash id="nv7"
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt update

apt install -y nvidia-container-toolkit

nvidia-ctk runtime configure --runtime=docker

systemctl restart docker
```

---

# 5. Verify GPU inside Docker

```bash id="nv8"
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

---

# 6. Run DeepStream Container

```bash id="nv9"
docker run -it --rm --gpus all \
--network=host \
-v $PWD:/workspace \
nvcr.io/nvidia/deepstream:7.0-gc-triton-devel
```

---

# 7. Install Python Dependencies

Inside container:

```bash id="nv10"
apt update

apt install -y \
python3-pip \
python3-dev \
build-essential \
cmake \
g++ \
python3-opencv \
python3-gi \
python3-gst-1.0 \
gir1.2-gstreamer-1.0 \
gstreamer1.0-tools \
gstreamer1.0-plugins-base \
gstreamer1.0-plugins-good \
gstreamer1.0-plugins-bad \
gstreamer1.0-plugins-ugly
```

---

# 8. Clone DeepStream Python Apps

```bash id="nv11"
cd /workspace

git clone https://github.com/NVIDIA-AI-IOT/deepstream_python_apps.git
```

---

# 9. Build PyDS Bindings

```bash id="nv12"
cd /workspace/deepstream_python_apps/bindings

mkdir -p build

cd build

cmake ..

make -j$(nproc)
```

Find wheel:

```bash id="nv13"
find . -name "*.whl"
```

Install wheel:

Example:

```bash id="nv14"
pip3 install ./pyds-1.1.11-py3-none-linux_x86_64.whl
```

---

# 10. Verify PyDS

```bash id="nv15"
python3
```

Inside Python:

```python id="nv16"
import pyds

print("PYDS SUCCESS")
```

Exit:

```python id="nv17"
exit()
```

---

# 11. Export DeepStream Libraries

```bash id="nv18"
export GST_PLUGIN_PATH=/opt/nvidia/deepstream/deepstream-7.0/lib/gst-plugins
```

```bash id="nv19"
export LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream-7.0/lib:$LD_LIBRARY_PATH
```

---

# 12. Create Project Structure

```bash id="nv20"
mkdir -p /workspace/phase1b_metropolis

cd /workspace/phase1b_metropolis

mkdir -p app
mkdir -p configs
mkdir -p outputs/videos
mkdir -p outputs/logs
mkdir -p outputs/screenshots
mkdir -p sample_videos
```

---

# 13. Copy Project Files

Copy:

* `main.py`
* `trajectory_engine.py`
* `collision_engine.py`
* `tracker_config.yml`

into the correct folders.

---

# 14. Fix Permissions

```bash id="nv21"
chmod -R 777 /workspace/phase1b_metropolis
```

---

# 15. Add Input Video

Place traffic video here:

```text id="nv22"
/workspace/phase1b_metropolis/sample_videos/crash.mp4
```

---

# 16. Verify NVIDIA Encoder

```bash id="nv23"
gst-inspect-1.0 nvv4l2h264enc
```

If plugin details appear → success.

---

# 17. Run the Pipeline

```bash id="nv24"
cd /workspace/phase1b_metropolis

python3 app/main.py
```

---

# Pipeline Working Explanation

# Step 1 — Video Input

Traffic CCTV footage is loaded into the DeepStream pipeline.

---

# Step 2 — TrafficCamNet Detection

TrafficCamNet performs:

* Vehicle detection
* Bounding box generation
* Confidence estimation

Detected objects include:

* Cars
* Trucks
* Buses

---

# Step 3 — NvDCF Tracking

NvDCF assigns persistent IDs to detected vehicles.

Example:

```text id="nv25"
Vehicle A → ID 1
Vehicle B → ID 2
```

This enables:

* Trajectory tracking
* Motion continuity
* Multi-frame reasoning

---

# Step 4 — Trajectory Analytics

The trajectory engine stores:

* Vehicle positions
* Motion history
* Motion vectors

It computes:

* Speed
* Direction
* Stability
* Sudden stops

---

# Step 5 — Collision Reasoning

The collision engine analyzes:

* Relative distance
* Relative speed
* Direction conflict
* Motion convergence
* Sudden deceleration
* Temporal persistence

False-positive suppression handles:

* Dense traffic
* Side-by-side vehicles
* Parallel movement
* Lane-following traffic

---

# Step 6 — Event Confirmation

A collision is confirmed only if:

* Multiple motion indicators align
* Confidence threshold is met
* Temporal persistence exists

---

# Step 7 — Output Generation

The system generates:

* Annotated output video
* Collision event logs
* Analytics overlays
* Event metadata

---

# Outputs

# Output Video

```text id="nv26"
outputs/videos/output.mp4
```

Contains:

* Bounding boxes
* Vehicle IDs
* Speed
* Direction
* Collision alerts

---

# Collision Logs

```text id="nv27"
outputs/logs/collision_log.json
```

Contains:

* Vehicle IDs
* Collision score
* Relative speed
* Timestamp
* Motion metadata

---

# Screenshots

```text id="nv28"
outputs/screenshots/
```

Contains:

* Collision evidence frames

---

# Optimizations Implemented

## Motion Analytics Improvements

* EMA speed smoothing
* Adaptive motion thresholds
* Motion consistency scoring
* Stability filtering

## Collision Intelligence Improvements

* Parallel traffic suppression
* Adaptive distance scaling
* Multi-frame persistence
* Slow collision support
* False-positive reduction

## Visualization Improvements

* Readable tracker IDs
* OSD overlays
* Rendered output pipeline
* GPU-accelerated encoding

---

# Advantages of DeepStream Approach

## GPU-Accelerated Pipeline

* Optimized NVIDIA inference
* TensorRT acceleration
* Efficient GPU utilization

## Scalable Infrastructure

* Real-time analytics
* Stream processing support
* Smart city deployment potential

## DeepStream Ecosystem

* GStreamer integration
* NVIDIA Metropolis compatibility
* Scalable deployment architecture

---

# Observations from Implementation

During experimentation:

* TrafficCamNet successfully detected and tracked vehicles
* The DeepStream infrastructure worked reliably
* GPU acceleration and rendering were stable

However:

* Bounding boxes were more generic compared to YOLO11
* Collision reasoning required extensive custom tuning
* Practical collision accuracy depended heavily on custom analytics logic

This highlighted that:

* DeepStream provides excellent infrastructure
* Intelligent collision reasoning still requires strong custom logic


# Final Outcome

The project successfully demonstrates:

* NVIDIA DeepStream pipeline integration
* Real-time GPU analytics
* TrafficCamNet detection
* NvDCF tracking
* Intelligent motion analytics
* Collision reasoning
* Smart traffic surveillance capabilities

The system forms a strong GPU-accelerated foundation for further intelligent traffic analytics development.
