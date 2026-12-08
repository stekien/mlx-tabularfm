# Third-Party Licenses & Attribution

`kumo-mlx` is an unofficial community Apple Silicon MLX port derived from
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models) (Kumo-Tabular).
It is not affiliated with or endorsed by NVIDIA Corporation or Kumo.ai.

Below are the licenses and notices of upstream and third-party works from which components of this
package are derived.

---

## 1. NVIDIA structured-data-models (`sdm` / Kumo-Tabular)
- Source: https://github.com/NVIDIA/structured-data-models
- Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- Code License: Apache License 2.0 (see `LICENSE`)
- Pretrained Weights (`nvidia/Kumo-Tabular`): OpenMDW-1.1 License Agreement (see https://huggingface.co/nvidia/Kumo-Tabular)

---

## 2. TabICLv2 (Query LogScale / GatedLogScale)
- Source: https://github.com/soda-inria/tabicl
- Used in: `kumo_mlx/model.py` (`LogScale`, `GatedLogScale`)

```text
BSD 3-Clause License

Copyright (c) 2025, Soda team @ Inria

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 3. TabFM (Fourier CellEmbedding)
- Source: https://github.com/google-research/tabfm
- Copyright 2026 Google LLC
- Used in: `kumo_mlx/model.py` (`CellEmbedding`)
- License: Apache License 2.0 (see `LICENSE`). This package does not download, bundle, or provide
  Google TabFM weights.

---

## 4. TabPFN Extensions (ECOC Multi-Class Extension)
- Source: https://github.com/PriorLabs/tabpfn-extensions
- Copyright 2025 Prior Labs GmbH
- Used in: `kumo_mlx/ecoc.py` (`ECOCMLX`)
- License: Apache License 2.0 (see `LICENSE`).
