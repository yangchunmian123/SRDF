# Third-party notices

## AASIST

The graph-attention, graph-pooling, residual-convolution and backend components
in `src/model.py` are adapted from AASIST. The input projection and spatial
feature interface are specific to this implementation.

- Source: [clovaai/aasist](https://github.com/clovaai/aasist)
- Original implementation: [models/AASIST.py](https://github.com/clovaai/aasist/blob/main/models/AASIST.py)
- License: [MIT](https://github.com/clovaai/aasist/blob/main/LICENSE)
- Paper: Jung et al., *AASIST: Audio Anti-Spoofing using Integrated
  Spectro-Temporal Graph Attention Networks*, ICASSP 2022.

Upstream license notice:

```text
Copyright (c) 2021-present NAVER Corp.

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
```

## Dependencies and data

PyTorch, TorchAudio, NumPy, SoundFile and tqdm are installed dependencies and
are not vendored here. Their licenses apply to their respective distributions.
Audio and generator assets are described in [dataset preparation](data/DATASET_PREPARATION.md).
