# Study data and checkpoint access

The versioned data file is
[equiso2_study_data_20261201_v1.zip](../data/equiso2_study_data_20261201_v1.zip).
Select **Download raw file** on its GitHub page. The same ZIP is prepared as a
separate Supporting Information file for the manuscript, in addition to the
Supplement PDF. The repository does not assign a DOI to this file.

After unzipping it, read `README.txt` and run `python verify.py` with Python 3.10+.
The standard-library verifier checks every file against `SHA256SUMS.txt`, the
actual data splits, search denominators, five-seed statistics and validation
Hessian errors. The ZIP's checksum is in `data/SHA256SUMS.txt` in this repository.

| Material | Archive location and scope |
|---|---|
| Actual HORM split | `splits/horm/`: 156,142 train and 16,394 validation record indices, original LMDB keys and payload hashes, component assignments and subset normalizer |
| Actual OpenREACT split | `splits/openreact/`: RTP reaction-group membership, 28,070 / 3,509 / 3,508 train / validation / test structures; full IRC/NMS evaluation plans |
| Numerical figure data | `figure_data/` and `FIGURE_MAP.csv`: current main Figures 1–6 and Supplement Figures 1–3, including all five AlphaNet seeds |
| Validation table | `validation/`: both models' 16,394 per-structure records and aggregate results |
| Reaction searches | `search/`: all 960 terminal cases for each model, including failures; success counts 801 EquiSO2, 809 LEFTNet, 699 EquiformerV2 |
| Trained EquiSO2 | `checkpoint/equiso2_horm_epoch1000.pt`: exact model tensors from the reported epoch-1000 checkpoint, model settings, embedded normalizer and provenance |

The inference checkpoint loads with the public implementation:

```python
import torch
from equiso2 import make_model
from equiso2.models.hess_so2_equiformer import HessSO2Config

saved = torch.load("checkpoint/equiso2_horm_epoch1000.pt",
                   map_location="cpu", weights_only=True)
model = make_model(HessSO2Config(**saved["model_config"])).eval()
model.load_state_dict(saved["model"], strict=True)
```

Outputs are physical atomization energies in eV and their derivatives with
coordinates in Angstrom. The normalizer contains fitting-loss scales; do not
multiply predictions by them. The export omits optimizer/RNG states and cannot
resume the original training. CPU loading and finite energy/force/Hessian
evaluation were checked; this is not a rerun of the search or timing experiments.

Original inputs remain with their providers:
[Transition1x](https://gitlab.com/matschreiner/Transition1x),
[HORM](https://github.com/deepprinciple/HORM),
[React-OT](https://github.com/deepprinciple/react-ot), and
[OpenREACT-CHON-EFH](https://doi.org/10.6084/m9.figshare.29189858).
The original [HORM baseline checkpoints](https://huggingface.co/yhong55/HORM)
are `left.ckpt` and `eqv2.ckpt`; hashes used in this study are recorded in the
archive. Their original terms apply.

The archived `archive/...` paths are provenance identifiers, not download links.
The core package contains numerical source data and parsed search outcomes;
the full raw Gaussian log corpus, every training checkpoint, campaign drivers
and proprietary executables are not included. The rxn26 logs used for the
workflow illustration are included. There is no blanket promise of additional
files being supplied on reasonable request.

HORM training and validation are component-disjoint from each other, but the
960-search benchmark is not component-disjoint from those splits. LEFTNet's
guarded FP64 validation variant differs from its search implementation. The
unresolved exploratory EFH diagnostic and the AlphaNet NMS outlier are retained.
