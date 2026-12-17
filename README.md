# Attention modules in PyTorch

[![tests](https://github.com/B-SHUBHAKER/attention-modules-pytorch/actions/workflows/tests.yml/badge.svg)](https://github.com/B-SHUBHAKER/attention-modules-pytorch/actions/workflows/tests.yml)

Channel and spatial attention blocks that re-weight CNN feature maps, written from
the papers and tested for the properties the papers state.

| Block | Paper | What it learns |
|---|---|---|
| `SE` | Hu, Shen and Sun, CVPR 2018 | one weight per channel from global average pooling and a two-layer bottleneck |
| `CBAM` = `ChannelAttention` + `SpatialAttention` | Woo, Park, Lee and Kweon, ECCV 2018 | channel weights from average and max pooling, then a spatial mask from a 7x7 convolution |
| `ECA` | Wang et al., CVPR 2020 | channel weights from a 1-D convolution across channels, no dimensionality reduction |

## Tests

- Parameter counts equal the closed forms: SE `2C(C/r) + C/r + C`, CBAM channel `2C(C/r)`, CBAM spatial `2k^2`, ECA `k`.
- ECA kernel size follows the paper's formula (C = 64, 256, 512, 2048 give k = 3, 5, 5, 7).
- Gates are sigmoids, so they lie in (0, 1) and never increase a feature's magnitude.
- The spatial mask does not depend on channel order (mean and max are symmetric).
- Gradients reach every parameter.

## Run

```bash
pip install torch pytest
python -m pytest -q
```

Study notes: [STUDY_REPORT.md](STUDY_REPORT.md). MIT licence.
