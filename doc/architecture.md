# Architecture

**SENSE** (*Stereo-Enhanced kNowledge-guided Gesture Encoder*) classifies 17 underwater diver gesture classes (16 positive gestures + `true_neg` / `"no gesture"`) from stereo image pairs.

## 1. End-to-End Pipeline

```text
Left Image (B, 3, 224, 224)  ──┐
                               ├─► BiChannelEncoder (EfficientNet-B4, shared weights)
Right Image (B, 3, 224, 224) ──┘        │
                                        ▼  (B, 1024) in stereo / (B, 512) in mono
                                SelfAttentionBlock (8 heads)
                                        │
                                        ▼
Gesture Class Prompts ──► GestureTextEncoder (all-MiniLM-L6-v2)
                                │
                                ▼  (17, D)
                        CrossModalFusion (8 heads)
                                │
                                ▼
                        CosineSimilarityHead (learnable τ, init 0.07)
                                │
                                ▼
                        Logits (B, 17)
```

### Core Components (`src/models/`)

| Module | Class | Role |
|---|---|---|
| [visual_encoder.py](../src/models/visual_encoder.py) | `BiChannelEncoder` | Extracts `out_dim` (512) features per view using a `timm` backbone (`efficientnet_b4` by default). Concatenates left and right features to `2 * out_dim` (1024) when `stereo_enabled=True`, or runs left-only (`out_dim`) when `stereo_enabled=False`. |
| [attention.py](../src/models/attention.py) | `SelfAttentionBlock` | Multi-head self-attention refinement over the visual representation (`num_heads=8`, `dropout=0.1`). |
| [text_encoder.py](../src/models/text_encoder.py) | `GestureTextEncoder` | Encodes CADDY class names (with overrides such as `true_neg -> "no gesture"`) using `sentence_bert` (`all-MiniLM-L6-v2`) and projects them to `visual_dim`. |
| [fusion.py](../src/models/fusion.py) | `CrossModalFusion` | Cross-modal attention between refined visual features and class text embeddings. |
| [classifier_head.py](../src/models/classifier_head.py) | `CosineSimilarityHead` | Computes scaled cosine similarity logits between fused visual features and class embeddings with a learnable temperature (`init_temp=0.07`). |
| [sense.py](../src/models/sense.py) | `SENSE` | Wires all components together and exposes `SENSE.from_config(cfg)`. |
| [baseline_adapter.py](../src/models/baseline_adapter.py) | `SingleImageTrainerModel` | Adapter for the Phase 4 single-image baseline (`resnet18` by default) so it can be trained and evaluated with the unified `Trainer` and `evaluate.py`. |
| [factory.py](../src/models/factory.py) | `build_model` | Dispatches on `model.architecture` (`"sense"` default, or `"single_image"`). |

## 2. Config-Driven Ablation Branches

`SENSE` implements ablation modes inside the same class ([src/models/sense.py](../src/models/sense.py)) so comparisons remain strictly apples-to-apples:

- **Stereo vs. Mono** (`model.stereo.enabled`): When `false`, `BiChannelEncoder` processes only the left image (`visual_dim = out_dim = 512`).
- **Text Guidance vs. Linear Head** (`model.text_guidance.enabled`): When `false`, `GestureTextEncoder`, `CrossModalFusion`, and `CosineSimilarityHead` are omitted and replaced by a plain `nn.Linear(visual_dim, num_classes)`.
- **Neither** (`stereo.enabled: false` and `text_guidance.enabled: false`): Backbone-matched mono + linear-head control (`configs/control_selected_recipe.yaml`).

## 3. Underwater Image Enhancement (`src/enhancement/`)

Optional preprocessing is controlled by `data.enhancement_method`:

- `none` — Raw CADDY stereo pairs.
- `funie_gan` — FUnIE-GAN generator ([src/enhancement/funie_gan.py](../src/enhancement/funie_gan.py)) using weights at `weights/funie_gan/generator.pth`.
- `waternet` — WaterNet ([src/enhancement/waternet.py](../src/enhancement/waternet.py)) using weights at `weights/waternet/waternet.pth`.

For training speed and determinism, enhanced images can be pre-cached to `data/processed/enhanced/` via `scripts/cache_enhanced_images.py`.

## 4. Training Loss & Progressive Unfreezing (`src/training/`)

- **Loss (`src/training/losses.py`)**: Combined `SenseLoss` weighting cross-entropy (`alpha = 0.7`, optionally inverse-frequency class-weighted via `class_weighted: true`) and InfoNCE contrastive loss (`beta = 0.3`).
- **Progressive Unfreezing (`src/training/trainer.py`)**: `PhaseController` manages a 3-phase schedule over 50 epochs (configured in `configs/base.yaml` and `configs/sense_full.yaml`):
  1. **Phase 1 (Epochs 1–10)**: Backbone frozen, `lr_scale = 1.0`.
  2. **Phase 2 (Epochs 11–30)**: Last 2 backbone blocks unfrozen, `lr_scale = 0.1`.
  3. **Phase 3 (Epochs 31–50)**: Full backbone unfrozen, `lr_scale = 0.3` (promoted from the P7.3 hyperparameter sweep).
- **Optimizer & Scheduler (`src/training/scheduler.py`)**: `AdamW` (`weight_decay = 1e-4`, `base_lr = 3.0e-4`) with `CosineAnnealingLR` (`t_max = 50`, `eta_min_ratio = 0.01`).
