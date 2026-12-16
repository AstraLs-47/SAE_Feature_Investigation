# SAE Feature Investigation: GPT-2 Small

Tests six SAE features (one per topic) to see whether they follow a language idea and whether they change the model's output when switched off (ablation) or pushed up (steering).

## Setup
- Model: GPT-2 Small (TransformerLens)
- SAE: `gpt2-small-res-jb` at `blocks.8.hook_resid_pre` (SAELens)
- Weights frozen, nothing trained. Runs on CPU.
- Versions: Python 3.13, PyTorch 2.14.1 (CPU), TransformerLens 4.5.0, SAELens 6.57.1, NumPy 2.4.6, pandas 2.2.3
- Other libraries: matplotlib, scikit-learn, psutil, jupyter

## Topics and features
| Topic | Latent ID | Target − contrast token |
|---|---|---|
| Negation | 11302 | ' false' − ' true' |
| Certainty | 23490 | ' uncertain' − ' certain' |
| Obligation | 14118 | ' required' − ' allowed' |
| Past/present | 3843 | ' past' − ' present' |
| Conditional | 16021 | ' conditional' − ' definite' |
| Word meaning ("bank") | 8449 | ' water' − ' money' |

## Files
- `sae_feature_investigation_group_7.ipynb`: main notebook, run top to bottom
- `sae_utils.py`: helper functions used by the notebook
- `prompts.json`: all prompts and topic settings
- `frozen_config.json`: settings saved before any test prompt is loaded (created by the notebook)
- `results/`: `combined_results.csv` and `.json` (one row per prompt and condition), `candidate_log.json`, `verdict_summary.csv`, `resource_log.json`
- `figures/`: all plots (PNG)
- `report.pdf`: 4-page report

## Frozen settings
- Position: last prompt token. Score = logit(target) − logit(contrast).
- Push size s = 15, also tested at 2s = 30. Chosen on dev data only.
- Three random-direction controls per push (seeds 0, 1, 2), same size, layer and position.
- No-change hook matches baseline within 1e-3 (largest difference 4.8e-6).
- Bootstrap: 2,000 resamples over whole pairs, seed 42. Global seed 42.
- Each topic: 10 dev pairs, 10 test pairs (two families of 5), 10 shared unrelated prompts.

## How to run
Put all files in one folder, then run:

```bash
pip install torch pandas numpy matplotlib scikit-learn psutil jupyter transformer-lens sae-lens
jupyter nbconvert --to notebook --execute sae_feature_investigation_group_7.ipynb
```

## Acknowledgements
I used AI help for parts of the code. I ran the notebook, and all reported numbers come from its outputs.
