# Model Architecture — Research & Real Results

## Literature comparison (informed the candidate shortlist)

DeepLabV3+ posts strong published IoU numbers (~93-94%) on some crack
benchmarks, but its atrous/ASPP downsampling tends to smear or lose 1-3px
structures — a direct risk for hairline/microcrack detection. Plain U-Net /
U-Net++ stay competitive specifically because full-resolution skip
connections preserve thin structures better. Attention-gated U-Net variants
show consistent hairline/microcrack recall gains in recent (2024-2025)
papers. The newest lightweight hybrid CNN-Transformer models (EfficientCrackNet,
Hybrid-Segmentor, LiteCrackSeg) post the best published accuracy/efficiency
tradeoffs but lack mature, tested public implementations — reimplementing one
from a paper was judged high-risk/low-reward for this timeline, so this
project used `segmentation_models_pytorch` (mature, MIT-licensed,
ImageNet-pretrained encoders) instead, and let empirical ablation — not a
literature number — pick the winner for *this* dataset.

"Attention U-Net" here means U-Net with `decoder_attention_type='scse'`
(Spatial + Channel Squeeze-and-Excitation, a real published attention
mechanism) — `segmentation_models_pytorch` doesn't ship the original Oktay et
al. additive attention-gate mechanism by that exact name, and this project
doesn't claim it does.

## The actual empirical results (`config/training_config.json`)

Real numbers from the Colab training run, not hand-picked:

**Architecture bake-off** (5 epochs, 2,000-image subset, val Dice):
| Architecture | Val Dice |
|---|---|
| **U-Net (ResNet34)** — winner | **0.728** |
| DeepLabV3+ (ResNet50) | 0.722 |
| U-Net + SCSE (EfficientNet-B0) | 0.703 |

Plain U-Net won on this dataset — consistent with the literature's caution
about DeepLabV3+ on thin structures, though the margin over DeepLabV3+ was
small (0.6 points) at this short training budget.

**Loss function ablation** (winning architecture):
| Loss | Val Dice |
|---|---|
| **Dice** — winner | **0.732** |
| Combo (Dice+BCE) | 0.727 |
| BCE | 0.721 |
| Tversky (α=0.3, β=0.7) | 0.703 |
| Focal | 0.687 |
| Lovasz | 0.473 |

**Preprocessing ablation** (winning architecture + loss):
| Pipeline | Val Dice |
|---|---|
| **Illumination correction + CLAHE** — winner | **0.727** |
| CLAHE + bilateral filter | 0.717 |
| CLAHE only | 0.715 |
| Raw (no preprocessing) | 0.659 |

Preprocessing mattered more than any other single ablation axis here (0.66 →
0.73 Dice) — illumination correction specifically helps because concrete
surface photos have real, uneven lighting/shadow that a flat CLAHE pass
doesn't fully correct.

**Augmentation ablation** (winning architecture + loss + preprocessing):
| Policy | Val Dice |
|---|---|
| **None** — winner | **0.743** |
| Full (geometric + photometric) | 0.722 |
| Standard | 0.716 |
| Geometric only | 0.715 |

Worth being honest about: no augmentation beat every augmented variant on
this short (5-epoch, 2,000-image subset) ablation window. This is plausible
but not certain to hold at full-scale training — augmentation's regularization
benefit typically shows up more over longer training runs and is more likely
to be underweighted in a short comparison like this one, since augmented
data slows early convergence. The methodology (ablate empirically, keep only
what wins) was followed faithfully rather than assumed; this is what it found
on this run, and it's reported as such rather than silently overridden.

## Final trained model

- **Architecture**: U-Net, ResNet34 encoder (ImageNet-pretrained)
- **Loss**: Dice
- **Preprocessing**: illumination correction + CLAHE
- **Augmentation**: none
- **Hyperparameters** (Optuna TPE, 10 trials): lr=1.18e-4, weight_decay=1.33e-5, AdamW, cosine schedule, batch size 8
- **Trained on**: 7,664 images, early-stopped at epoch 11
- **Held-out test set** (927 images): Dice 0.785, IoU 0.646, precision 0.779, recall 0.791
- **Held-out hairline-crack set** (DeepCrack's own 237-image test split): Dice 0.815, IoU 0.688, precision 0.814, recall 0.815

The hairline-specific split scoring *higher* than the general test set is a
meaningful result: it means the model isn't just accurate on average while
quietly failing at the fine/hairline cracks this project specifically cares
about — it's doing at least as well there.

See `docs/training_curves.png` for the loss/Dice curves from the final
training run, and `docs/training_metrics.json` if present for the raw
exported metrics.
