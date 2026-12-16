# NOTICES

This repository incorporates material as listed below or described in the code.

#### Component.

torch scatter in src/skala/utils/scatter.py

#### Open Source License/Copyright Notice.

Copyright (c) 2020 Matthias Fey <matthias.fey@tu-dortmund.de>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

#### Component.

GauXC (https://github.com/wavefunction91/GauXC): the SkalaXC library
(SkalaXC/) is built on, and statically embeds, GauXC, and its reference data in
SkalaXC/tests/ref_data was copied from GauXC (h2o2_def2-tzvp.hdf5 from the
GauXC repository; skala_he_def2qzvp_*_uks.hdf5 from the GauXC-Skala release,
where they are named onedft_he_def2qzvp_*_uks.hdf5)

#### Open Source License/Copyright Notice.

GauXC Copyright (c) 2020-2024, The Regents of the University of California,
through Lawrence Berkeley National Laboratory (subject to receipt of
any required approvals from the U.S. Dept. of Energy).

(c) 2024-2025, Microsoft Corporation

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

(1) Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

(2) Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

(3) Neither the name of the University of California, Lawrence Berkeley
National Laboratory, U.S. Dept. of Energy nor the names of its contributors
may be used to endorse or promote products derived from this software
without specific prior written permission.


THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

You are under no obligation whatsoever to provide any bug fixes, patches,
or upgrades to the features, functionality or performance of the source
code ("Enhancements") to anyone; however, if you choose to make your
Enhancements available either publicly, or directly to Lawrence Berkeley
National Laboratory, without imposing a separate written license agreement
for such Enhancements, then you hereby grant the following license: a
non-exclusive, royalty-free perpetual license to install, use, modify,
prepare derivative works, incorporate into other computer software,
distribute, and sublicense such enhancements or derivative works thereof,
in binary and source code form.

## SkalaXC third-party notices

In addition to GauXC above, SkalaXC builds can incorporate the components below.
This includes code compiled from headers, even when the headers themselves are
not installed. Components depend on the selected build options. The license
texts are in [SkalaXC/licenses](SkalaXC/licenses/).

| Component | Use | License and notice |
| --- | --- | --- |
| [ExchCXX](https://github.com/wavefunction91/ExchCXX/tree/67be5c6ebe1e5b1a32f2c3fd1c5bf4cbfe48f769) | GauXC functional evaluation | [BSD-3-Clause-LBNL](SkalaXC/licenses/ExchCXX.txt) |
| [IntegratorXX](https://github.com/wavefunction91/IntegratorXX/tree/2620fbf3ec6c1556e28f90113e82017c63e6eafb) | Quadrature | [BSD-3-Clause](SkalaXC/licenses/IntegratorXX.txt) |
| [gau2grid](https://github.com/wavefunction91/GauXC/tree/f8f11be83d8916772cdc822f8568ac5da7684b5f/external/gau2grid) | Sources included in GauXC | [BSD-3-Clause](SkalaXC/licenses/gau2grid.txt) |
| [Libxc](https://gitlab.com/libxc/libxc/-/tree/7.0.0) | ExchCXX functional evaluation | [MPL-2.0](SkalaXC/licenses/MPL-2.0.txt) |
| [Eigen](https://gitlab.com/libeigen/eigen/-/tree/5.0.1) | Linear algebra headers | [MPL-2.0](SkalaXC/licenses/MPL-2.0.txt) |
| [HighFive](https://github.com/highfive-devs/highfive/tree/v2.9.0) | HDF5-enabled builds | [BSL-1.0](SkalaXC/licenses/HighFive.txt) |
| [JSON for Modern C++](https://github.com/nlohmann/json) | JSON headers | [MIT](SkalaXC/licenses/nlohmann-json.txt) |
| [CUB DeviceScan](https://github.com/NVIDIA/cccl/tree/main/cub) | CUDA builds | [BSD-3-Clause](SkalaXC/licenses/CUB.txt) |
| [nanobind](https://github.com/wjakob/nanobind) | Python extension | [BSD-3-Clause](SkalaXC/licenses/nanobind.txt) |
| [robin-map](https://github.com/Tessil/robin-map) | Hash table included with nanobind | [MIT](SkalaXC/licenses/robin-map.txt) |

HighFive: Copyright (c) 2015-2022 Blue Brain Project/EPFL and contributors.
Additional MIT credits in the JSON headers: Copyright (c) 2008-2009 Björn Hoehrmann,
2009 Florian Loitsch, 2016-2021 Evan Nemerson and 2018 The Abseil Authors.
CUB DeviceScan: Copyright (c) 2011 Duane Merrill and 2011-2026 NVIDIA CORPORATION.
All rights reserved.

### Source availability for MPL-2.0 components

The covered files in Libxc and Eigen are available under the Mozilla Public
License, version 2.0. Obtain the unmodified sources used by the default CMake
fallbacks from [Libxc 7.0.0](https://gitlab.com/libxc/libxc/-/archive/7.0.0/libxc-7.0.0.tar.gz)
and [Eigen 5.0.1](https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz).
For binaries built with different revisions or patches, distributors must
provide recipients with access to the corresponding covered sources, including
modifications, and update the source locations accordingly.
