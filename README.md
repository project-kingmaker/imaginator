# 🎨 Imaginator

### End-to-End FLUX.2 LoRA Training & Data Engineering Engine for Apple Silicon

[![Base Model: FLUX.2-klein-4B](https://img.shields.io/badge/Base%20Model-FLUX.2--klein--4B-FF6B6B.svg)](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
[![Engine: MLX & mflux](https://img.shields.io/badge/Engine-Apple%20MLX%20%7C%20mflux-007AFF.svg)](https://github.com/filipstrand/mflux)
[![Hardware: Apple Silicon](https://img.shields.io/badge/Hardware-Apple%20Silicon%20%28M--Series%29-333333.svg)](#technical-deep-dive-apple-silicon-memory-engineering)
[![VRAM Target: 16 GB Unified RAM](https://img.shields.io/badge/VRAM%20Budget-16%20GB%20Optimized-34C759.svg)](#the-token-reduction-breakthrough)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-4%20Model%20Releases-FFD21E.svg)](#-flagship-case-study-comic-illustration-model-suite)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

---

**Imaginator** is a production-grade, hardware-conscious fine-tuning framework and data pipeline designed to train high-quality LoRA adapters on cutting-edge diffusion models ([FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)) **locally on Apple Silicon (M-Series Macs)**.

Built on Apple MLX and [mflux](https://github.com/filipstrand/mflux), Imaginator removes the prohibitive cloud GPU barrier for modern diffusion model training by combining **token-optimized VLM auto-captioning** (running comfortably on 16 GB unified RAM without OOM crashes) with **8-bit quantized Low-Rank Adaptation (QLoRA)**.

![Comic Illustration LoRA Example](https://huggingface.co/itslenoid/flux2-klein-4b-comic-lora/resolve/main/example-output.png)
*Output generated with the Comic Illustration LoRA trained using Imaginator: "A black and white comic illustration of a software engineer at a multi-monitor workstation, detailed line art, crosshatching, technical schematics on the wall, high contrast."*

---

## 🌟 Key Highlights

- **Local-First Apple Silicon Architecture**: 100% native execution on Apple Metal via MLX. Train modern 4B-parameter diffusion models directly on consumer Mac hardware (e.g., M1/M2/M3/M4 Pro and Max).
- **Zero-OOM Auto-Captioning Pipeline**: Solves the MLX vision-encoder memory explosion bug by pre-scaling inputs, reducing visual tokens from ~1,000 down to ~100 and shrinking peak VRAM from >8 GB down to **1.2 GB**.
- **Automated Dataset Engineering**: Automated square center-cropping, resolution scaling (512×512), grayscale/tonal normalization, collision-free batch file management, and paired metadata generation.
- **Precision Target LoRA Layers**: Configurable rank-16 injection across single and double transformer blocks (cross-attention, self-attention, and MLP feedforward layers) with gradient checkpointing.
- **Production Proven**: Powers the [FLUX.2 Klein Comic Illustration](https://huggingface.co/itslenoid/flux2-klein-4b-comic-lora) model family on Hugging Face, published across dynamic LoRA and pre-fused standalone weights.

---

## 🏆 Flagship Case Study: Comic Illustration Model Suite

Imaginator was utilized to curate, caption, and train the **Comic Illustration FLUX.2** family of models, specialized in intricate line art, dense crosshatching, technical schematics, and high-contrast graphic novel styling:

| Model Variant | Hugging Face Repository | Format | Adaptation Scale ($\alpha$) | Architectural Characteristics | Best Used For |
|:---|:---|:---|:---|:---|:---|
| **Dynamic LoRA** | [**`flux2-klein-4b-comic-lora`**](https://huggingface.co/itslenoid/flux2-klein-4b-comic-lora) | Safetensors (~99 MB) | Configurable ($0.0 \le s \le 2.0$) | Full prompt flexibility, dynamic scale sweeping, multi-adapter chaining. | Custom inference pipelines, storage-constrained workflows. |
| **Fused Model 1.0x** | [**`flux2-klein-4b-comic-fused-1x`**](https://huggingface.co/itslenoid/flux2-klein-4b-comic-fused-1x) | Standalone Safetensors (~4B) | Baked $1.0\times$ | High compositional fidelity, balanced crosshatching, strict prompt compliance. | Technical diagrams, blueprints, clean line art. |
| **Fused Model 1.5x** | [**`flux2-klein-4b-comic-fused-1.5x`**](https://huggingface.co/itslenoid/flux2-klein-4b-comic-fused-1.5x) | Standalone Safetensors (~4B) | Baked $1.5\times$ | Balanced aesthetic saturation, pronounced ink shading, dynamic backgrounds. | Comic book panels, character illustrations, cyberpunk scenes. |
| **Fused Model 2.0x** | [**`flux2-klein-4b-comic-fused-2x`**](https://huggingface.co/itslenoid/flux2-klein-4b-comic-fused-2x) | Standalone Safetensors (~4B) | Baked $2.0\times$ | Aggressive style dominance, maximum ink density, stark woodcut/engraving contrast. | Dark graphic novels, noir posters, heavy pulp art. |

---

## 🔄 End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph DataPrep ["1. Data Ingestion & Curation"]
        A["Raw Images (PNG, JPG, WebP)"] --> B["scripts/rename_images.py"]
        B --> C["Square Center-Crop & Resize (512x512)"]
        C --> D["Grayscale & Contrast Normalization"]
        D --> E["Normalized Dataset (training/imageN.jpeg)"]
    end

    subgraph AutoCaption ["2. Memory-Optimized VLM Captioning"]
        E --> F["scripts/caption_images.py"]
        F --> G["Pre-Resize to 224px (90% Visual Token Reduction)"]
        G --> H["mlx-community/SmolVLM-256M-Instruct-4bit"]
        H --> I["Garbage Collection & Metal Sync (every 5 imgs)"]
        I --> J["Paired Training Captions (training/imageN.txt)"]
    end

    subgraph Training ["3. Apple Silicon QLoRA Fine-Tuning"]
        E & J --> K["mflux Training Loop (train_flux2.json)"]
        K --> L["8-Bit Quantized Base: FLUX.2 Klein 4B"]
        L --> M["Target Attention & MLP Layers (Rank 16)"]
        M --> N["Gradient Checkpointing & Low-RAM Mode"]
        N --> O["Periodic Checkpointing (training/checkpoints/)"]
    end

    subgraph Deployment ["4. Export & Model Hub Distribution"]
        O --> P["Dynamic LoRA Adapter (.safetensors, ~99MB)"]
        O --> Q["Fused Full Checkpoints (1.0x, 1.5x, 2.0x)"]
        P & Q --> R["Hugging Face Hub Release"]
    end

    style DataPrep fill:#f8f9fa,stroke:#dee2e6,stroke-width:1px
    style AutoCaption fill:#e8f4fd,stroke:#74c0fc,stroke-width:1px
    style Training fill:#f3f0ff,stroke:#b197fc,stroke-width:1px
    style Deployment fill:#ebfbee,stroke:#8ce99a,stroke-width:1px
```

---

## ⚡ Technical Deep Dive: Apple Silicon Memory Engineering

Fine-tuning diffusion models and running Vision Language Models on unified memory hardware (such as 16 GB Apple Silicon MacBooks) presents unique memory challenges. Imaginator applies two major engineering solutions to ensure reliable execution:

### 1. The Token-Reduction Breakthrough

Vanilla `mlx-vlm` vision encoders automatically up-scale input images to 512px internally. In SmolVLM and similar architectures:
- **512px scaling** produces $\approx 1,000$ visual tokens per image.
- Processing 1,000 tokens through the multi-head attention blocks spikes Metal GPU memory past **8 GB** for a single image, causing out-of-memory (OOM) kernel panics on 16 GB unified memory systems.

**Imaginator's Solution:**
`scripts/caption_images.py` pre-scales images to **224px** using high-quality anti-aliased resampling before feeding them to the VLM inference engine.

| Ingestion Strategy | Input Resolution | Visual Token Count | Peak Metal VRAM | Speed per Image (M1 Pro) | 16 GB RAM Stability |
|:---|:---|:---|:---|:---|:---|
| **Default MLX-VLM** | 512×512 | $\approx 1,000$ tokens | $> 8.0\text{ GB}$ | Fails / Throttles | ❌ **OOM Crash** |
| **Imaginator Engine** | **224×224** | **$\approx 100$ tokens** | **$1.2\text{ GB}$** | **$\approx 1.5\text{ seconds}$** | ✅ **Stable & Cool** |

### 2. Metal Unified Memory Heap Management

Metal's unified memory allocator does not immediately reclaim tensor buffers under continuous inference loops. Imaginator enforces a periodic synchronization barrier:

```python
# scripts/caption_images.py
if (idx + 1) % 5 == 0:
    gc.collect()
    mx.synchronize()  # Flush asynchronous Metal GPU command queues
```

This prevents unified RAM fragmentation over large dataset sweeps.

---

## 🤖 Recommended Workflow: Agent-Driven Execution

While all scripts can be executed manually from a standard terminal, **running Imaginator via dialogue with an autonomous AI coding agent (such as [`opencode`](https://github.com/opencode-ai/opencode), Claude Code, or Antigravity) is the strongly recommended workflow**.

### Why Run With an Agent?

Generative diffusion pipelines and VLM data preparation are long-running, multi-stage processes that inevitably encounter real-world operational friction:
- **Transient Network Timeouts**: Downloading multi-gigabyte base model weights or VLM checkpoints from Hugging Face can experience connection resets or timeouts.
- **Metal Memory Fragmentation**: Processing extensive image sets can occasionally cause transient Metal buffer spikes on consumer hardware.
- **Background Process Drops**: Multi-hour training loops can be interrupted by system sleep, process timeouts, or memory pressure.

When driving the pipeline through a conversational CLI agent like `opencode`, the agent does not merely execute commands—**it anticipates failure modes, runs self-monitoring background loops, and self-heals issues automatically**:

1. **Self-Healing Downloads**: Catches Hugging Face socket drops or HTTP 504 timeouts, applying exponential backoff and resuming from local caches without starting over.
2. **Dynamic Memory Scaling**: If a VLM batch hits Metal memory pressure, the agent automatically detects the warning, adjusts `--max-size` (e.g. from 224px down to 192px) or decreases `--max-tokens`, and resumes seamlessly.
3. **Automated Training Checkpoint Resuming**: If a training run is interrupted, the agent inspects `training/checkpoints/`, identifies the most recent `.zip` checkpoint, and resumes training from that exact step.
4. **Data Pairing Verification**: Before launching training, the agent verifies that every `.jpeg` image has an intact, non-empty `.txt` caption pair.

```bash
# Example: Launching an autonomous run via opencode
opencode "Run the Imaginator pipeline on new images in training/: normalize them, generate VLM captions, and train a 500-step FLUX.2 LoRA with mflux. Monitor execution and self-heal any timeouts or memory pressure."
```

> [!TIP]
> **For Autonomous Agents:** Detailed runtime contracts, command parameters, idempotency guidelines, and the failure-recovery matrix are documented in [AGENTS.md](AGENTS.md).

---

## 🛠️ Quickstart Guide

### 1. Installation & Environment Setup

Clone the repository and install dependencies using [`uv`](https://github.com/astral-sh/uv) or standard Python `pip`:

```bash
git clone https://github.com/project-kingmaker/imaginator.git
cd imaginator

# Create virtual environment (Python 3.12 recommended)
uv venv .venv --python 3.12
source .venv/bin/activate

# Install core dependencies
uv pip install -U mlx-vlm Pillow mflux
```

### 2. Prepare & Normalize Dataset

Place your raw source images (any mix of `.png`, `.jpg`, `.webp`) into a folder (e.g. `raw_images/` or `training/`). Run the pre-processing script:

```bash
python scripts/rename_images.py training/
```

**What it does:**
- Center-crops images to square 1:1 aspect ratio.
- Resizes to exact **512×512** pixels with high-fidelity Lanczos resampling.
- Converts images to grayscale for consistent tonal distribution.
- Renames files sequentially (`image1.jpeg`, `image2.jpeg`, ...) using collision-safe atomic staging.

### 3. Generate High-Quality VLM Captions

Auto-caption the curated dataset using the memory-optimized SmolVLM engine:

```bash
# Run with optimized defaults (SmolVLM-256M 4-bit, 224px limit)
python scripts/caption_images.py training/

# Or dry-run to verify uncaptioned files
python scripts/caption_images.py training/ --dry-run
```

**Custom Prompts & Token Limits:**
```bash
python scripts/caption_images.py training/ \
  --prompt "Describe this comic illustration in detail: character, action, crosshatching, background." \
  --max-tokens 80
```

Each image receives a matching `.txt` caption file in the same directory (`image1.jpeg` $\leftrightarrow$ `image1.txt`), conforming to standard diffusion dataset specifications.

### 4. Train FLUX.2 Klein 4B LoRA

Configure your training parameters in `train_flux2.json` or run the training command via `mflux`:

```bash
mflux-train --config train_flux2.json
```

**Key Training Hyperparameters (`train_flux2.json`):**
```json
{
  "model": "flux2-klein-base-4b",
  "data": "training",
  "seed": 42,
  "steps": 500,
  "guidance": 4.0,
  "quantize": 8,
  "max_resolution": 512,
  "low_ram": true,
  "gradient_checkpointing": true,
  "training_loop": {
    "num_epochs": 5,
    "batch_size": 1,
    "timestep_low": 4,
    "timestep_high": 45
  },
  "optimizer": {
    "name": "AdamW",
    "learning_rate": 0.0001
  },
  "checkpoint": {
    "output_path": "checkpoints",
    "save_frequency": 50
  }
}
```

---

## 📂 Repository Structure

```
imaginator/
├── README.md               # Framework documentation & showcase
├── train_flux2.json        # LoRA architecture & training config
├── scripts/
│   ├── rename_images.py    # Dataset normalization & sequential staging
│   └── caption_images.py   # Token-optimized VLM caption generation
└── training/
    ├── image1.jpeg         # Processed 512x512 training image
    ├── image1.txt          # Paired VLM descriptive caption
    ├── ...
    └── checkpoints/        # Saved LoRA adapter checkpoints (.zip / .safetensors)
```

---

## 🎨 Prompt Engineering & Generation Guide

When running inference with models trained via Imaginator (such as the Comic Illustration LoRA), use the following prompting conventions:

### Recommended Trigger Keywords
- **Core Style**: `black and white comic illustration`, `pen and ink`, `comic panel`
- **Linework & Shading**: `detailed line art`, `dense crosshatching`, `fine ink linework`, `stippling`
- **Lighting & Contrast**: `high contrast`, `dramatic shadows`, `deep blacks`, `technical schematics`

### Sample Prompt
```text
a black and white comic illustration of an engineer at a soldering workstation,
surrounded by retro electronic hardware, intricate technical blueprints pinned to the wall,
detailed ink linework, fine crosshatching, dramatic chiaroscuro lighting
```

---

## 📄 License & Attribution

This project is licensed under the **Apache 2.0 License** — see the [LICENSE](LICENSE) file for details.

The trained model weights are released openly on Hugging Face:
- [itslenoid/flux2-klein-4b-comic-lora](https://huggingface.co/itslenoid/flux2-klein-4b-comic-lora)
- [itslenoid/flux2-klein-4b-comic-fused-1x](https://huggingface.co/itslenoid/flux2-klein-4b-comic-fused-1x)
- [itslenoid/flux2-klein-4b-comic-fused-1.5x](https://huggingface.co/itslenoid/flux2-klein-4b-comic-fused-1.5x)
- [itslenoid/flux2-klein-4b-comic-fused-2x](https://huggingface.co/itslenoid/flux2-klein-4b-comic-fused-2x)
