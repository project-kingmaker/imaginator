# AGENTS.md — Autonomous Agent Operating Protocol

You are operating inside **Imaginator**, an Apple Silicon (MLX) training pipeline for FLUX.2 LoRA models. Use this protocol to execute data prep, auto-captioning, and training autonomously, anticipating and self-healing failures.

---

## ⚡ Environment Preflight

Verify environment before executing any pipeline step:
```bash
# 1. Verify Apple Silicon Metal support
python3 -c "import mlx.core as mx; assert mx.metal.is_available(), 'Metal unavailable'"

# 2. Activate or initialize virtual environment
source .venv/bin/activate 2>/dev/null || (uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install -U mlx-vlm Pillow mflux)
```

---

## 📋 Execution Command Reference

Execute stages sequentially. Scripts are idempotent and support safe re-runs:

| Stage | Command | Purpose & Guardrails |
|:---|:---|:---|
| **1. Curation** | `python scripts/rename_images.py [DIR]` | Center-crops, desaturates, resizes to 512×512, renames sequentially. Safe to re-run. |
| **2. Dry Run** | `python scripts/caption_images.py [DIR] --dry-run` | Audits dataset. Identifies images lacking `.txt` captions. |
| **3. Captioning** | `python scripts/caption_images.py [DIR] --max-size 224 --max-tokens 60` | Generates paired captions via SmolVLM 4-bit. Keeps peak VRAM $\le$ 1.2 GB. |
| **4. Training** | `mflux-train --config train_flux2.json` | Runs 8-bit QLoRA on FLUX.2 Klein 4B. Checkpoints save every 50 steps. |

---

## 🛡️ Failure & Auto-Recovery Matrix

When running pipeline stages headlessly, intercept errors and apply these automated remediation actions:

| Symptom / Error | Root Cause | Autonomous Remediation Protocol |
|:---|:---|:---|
| `HTTPError` / `ReadTimeout` during model download | Transient Hugging Face network drop | Sleep with exponential backoff (`sleep 5`), then retry command. Weights resume from `~/.cache/huggingface/hub/`. |
| `Metal GPU Out of Memory` / Process killed | Vision token explosion or memory fragmentation | Re-run captioning with reduced tokens & resolution: `python scripts/caption_images.py [DIR] --max-size 192 --max-tokens 40`. Existing `.txt` files will be skipped. |
| Training process interrupted or aborted | Power event, user stop, or process timeout | 1. Check `training/checkpoints/` for the latest `*_checkpoint.zip`.<br>2. Update `train_flux2.json` step count or point resume flag to latest checkpoint.<br>3. Restart `mflux-train`. |
| Unpaired images (`.jpeg` without `.txt`) | Captioning crashed mid-batch | Run `python scripts/caption_images.py [DIR]`. The script automatically identifies and processes only uncaptioned images. |
| Corrupt image file (`UnidentifiedImageError`) | Bad download or invalid format | Quarantine or delete the offending image, then re-run `rename_images.py [DIR]` to maintain sequential numbering. |

---

## ✅ Completion Verification Checklist

Before reporting task completion to the user, execute these validation gates:
1. **Pairing Integrity**: Verify count of `.jpeg` equals count of `.txt` files in `training/`:
   ```bash
   test $(ls -1 training/*.jpeg | wc -l) -eq $(ls -1 training/*.txt | wc -l) && echo "DATASET PAIRED OK"
   ```
2. **Caption Quality**: Ensure no zero-byte `.txt` files exist:
   ```bash
   find training/ -name "*.txt" -size 0
   ```
3. **Checkpoint Verification**: Verify at least one valid checkpoint `.zip` exists in `training/checkpoints/`:
   ```bash
   ls -la training/checkpoints/*.zip 2>/dev/null || ls -la training/checkpoints/checkpoints/*.zip
   ```
