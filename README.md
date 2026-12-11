<h1 align="center">SRDF: A Benchmark for<br>Stereo Reconstruction Deepfake Detection</h1>

<p align="center"><b>AAAI 2027</b></p>

<p align="center">
  Xiaoxuan Guo, Jiayi Zhou, Yuankun Xie, Zihan Ma, Changhao Zhang,<br>
  Hengyan Huang, Xiaoying Huang, Haonan Cheng, Long Ye, and Qin Zhang
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.17016"><img src="https://img.shields.io/badge/Paper-arXiv%3A2612.17016-blue" alt="Paper on arXiv" height="28"></a>
  &nbsp;
  <a href="https://github.com/yangchunmian123/SRDF"><img src="https://img.shields.io/badge/Code-GitHub-blue" alt="Code on GitHub" height="28"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/yangchunmian123/SRDF"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-blue" alt="SRDF Dataset" height="28"></a>
</p>



<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#results">Results</a> ·
  <a href="#1-data-preparation">Data</a> ·
  <a href="#2-environment-setup">Setup</a> ·
  <a href="#3-pretrained-model">Model</a> ·
  <a href="#4-training">Training</a> ·
  <a href="#5-evaluation">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/stereo_reconstruction.png" alt="Native stereo capture and mono-to-stereo reconstruction of the same speech with a different apparent spatial direction" width="900">
</p>

<p align="center"><em>The speech can remain genuine while its apparent spatial origin is reconstructed.</em></p>

## Overview

This is the official repository for **“SRDF: A Benchmark for Stereo Reconstruction Deepfake Detection”**, accepted at **AAAI 2027**.

SRDF evaluates whether inter-channel spatial relationships originate from **physical stereo capture** or **mono-to-stereo (M2S) reconstruction**. It pairs **88,993 native stereo segments** from CHiME-6 and EasyCom with **622,951 reconstructions** from seven M2S systems, yielding **711,944 recordings**.

- **Paired benchmark.** The same speech source is retained across native stereo and seven reconstructed versions.
- **Source and generator generalization.** Strict source-disjoint evaluation and a complementary Full unseen-generator stress test use one development-selected model.
- **Spatially grounded reference.** TCSE combines inter-channel level difference with a unit-circle phase representation and an AASIST backend.

The release includes **training and evaluation code, original protocol indexes, controlled AASIST input-feature recipes, and the pretrained TCSE-AASIST checkpoint**. For audio access, see the [SRDF dataset page](https://huggingface.co/datasets/yangchunmian123/SRDF).

### TCSE-AASIST

**Topology-Consistent Spatial Encoding (TCSE)** represents phase differences by their cosine and sine, preserving periodic neighborhoods around the phase-wrap boundary. Together with inter-channel level difference (ILD), these features provide explicit spatial evidence for detection.

<p align="center">
  <img src="assets/tcse_aasist.png" alt="Unit-circle phase encoding and the TCSE-AASIST detection pipeline" width="1000">
</p>

<p align="center"><em>ILD and unit-circle IPD features are concatenated and passed to the AASIST backend.</em></p>

<details>
<summary><b>Feature definition and model configuration</b></summary>

For independent left/right STFTs:

```text
ILD      = 10 * log10((abs(X_L) + 1e-9) / (abs(X_R) + 1e-9))
delta    = angle(X_L) - angle(X_R)
features = concat(ILD, cos(delta), sin(delta))
logits   = AASISTBackend(features)
```

| Component | Setting |
| --- | --- |
| Input | Two-channel audio, 16 kHz, 4 seconds |
| Cropping | Random for training; center for evaluation; zero padding for short clips |
| STFT | 1024-point Hann window, 512-sample hop |
| Features | 513 bins × 3 components = **1539 features per frame** |
| Backend | 128-dimensional input projection followed by AASIST |
| Parameters | **513,162** |

ILD uses the magnitude ratio in the equation above. TCSE uses no Mel features, wrapped-IPD statistics, additional feature normalization or waveform augmentation. Unit-circle encoding has no trainable parameters; the backend projection depends on input size. The historical experiment identifier `G_CS1` denotes TCSE-AASIST.

</details>

## Results

**Paper-reported EER (%)**, canonical seed-42 run. Lower is better.

| Evaluation protocol | Overall | Seen S0-S2 | Unseen S3-S6 |
| --- | ---: | ---: | ---: |
| **Strict source-disjoint** | **2.332** | 0.011 | **3.323** |
| Full unseen-generator stress test | 3.178 | 0.011 | 3.310 |

The same checkpoint is used for both protocols. Generator-wise reference results are provided in [RESULTS.md](RESULTS.md).

<details>
<summary><b>Released-checkpoint validation and numerical differences</b></summary>

The bundled checkpoint was evaluated on the complete Full and Strict sets. Two cells differ from the paper/supplement at three decimals:

| Metric | Paper / supplement | Released checkpoint |
| --- | ---: | ---: |
| Strict overall | 2.332 | 2.333536 |
| Full S3 | 1.939 | 1.940602 |

The other TCSE cells agree at three decimals. A fresh seed-42 training run selected epoch 10 and obtained **2.506154% Strict overall EER**. Training and full evaluation used RTX 3090 GPUs under a 64 GiB account memory limit; the paper's training platform was one A100 80 GB. Full measurements, environments and numerical observations are retained in [REPRODUCTION.md](REPRODUCTION.md).

The paper's eight-seed analysis finds comparable mean overall EER for unit-circle and wrapped IPD, with different variance and medians. The canonical seed-42 improvement does not imply an improvement for every seed.

</details>

## 1. Data Preparation

Obtain the **fixed SRDF waveform package** from the [dataset page](https://huggingface.co/datasets/yangchunmian123/SRDF) and use its extracted root as `--dataset_root`. The compressed train/dev/Full/Strict protocols are already included in `data/`.

```text
SRDF_AUDIO/
├── bonafide/                  # Native stereo recordings
└── spoof/
    ├── binaural_speech/       # S0 · seen
    ├── diff_stereo/           # S1 · seen
    ├── nfs_binaural/          # S2 · seen
    ├── ambisonizer/           # S3 · unseen
    ├── bewo/                  # S4 · unseen
    ├── binaural_grad/         # S5 · unseen
    └── point2sound/           # S6 · unseen
```

Protocol paths are relative to `SRDF_AUDIO/`; preserve their original names. Audio must be **two-channel, 16 kHz**. The loader performs cropping/padding and expects audio to be prepared at this format.

| Partition | Bona fide | Seen spoof | Unseen spoof | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 73,756 | 221,268 | 0 | **295,024** |
| Development | 6,299 | 18,897 | 0 | **25,196** |
| Strict evaluation | 8,938 | 26,814 | 35,752 | **71,504** |
| Full stress test | 8,938 | 26,814 | 355,972 | **391,724** |

**Strict** evaluates all seven generators on held-out source recordings. **Full** additionally includes S3-S6 reconstructions of training/development sources. S0-S2 are used for training; S3-S6 are held-out generators. See [dataset preparation](data/DATASET_PREPARATION.md) for provenance and access terms, and [systems.tsv](data/systems.tsv) for the system mapping.

## 2. Environment Setup

Use **Python 3.10** and **PyTorch/TorchAudio 2.1.2**. Run all commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CUDA 12.1
python -m pip install torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

<details>
<summary><b>CPU installation and Windows activation</b></summary>

For CPU use, replace the PyTorch installation command with:

```bash
python -m pip install torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cpu
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The multiline shell examples below use Bash continuations. On PowerShell, run the same Python commands on one line.

</details>

Verify the bundled protocols and check the extracted audio paths:

```bash
python -m src.check_data --verify_bundled
python -m src.check_data \
  --protocol data/protocol_eval.tsv.gz \
  --dataset_root /path/to/SRDF_AUDIO \
  --check_files --audio_checks 8
```

The second command checks file existence for every indexed row and audio headers for eight clips.

## 3. Pretrained Model

The **paper checkpoint is included** in the repository:

```text
checkpoints/
├── tcse_aasist.pt             # Paper model: seed 42, epoch 12
└── tcse_aasist.json           # Model and validation metadata
```

The inference export preserves all **246 state tensors**, embeds its model configuration, and omits optimizer state and machine paths. No separate model download is needed. Verify it, then proceed to [evaluation](#5-evaluation):

```bash
python -m scripts.check_release --require_checkpoint
```

## 4. Training

Train TCSE-AASIST using the paper recipe:

```bash
python -m src.train \
  --config configs/tcse_aasist.json \
  --dataset_root /path/to/SRDF_AUDIO \
  --output_dir runs/tcse_seed42
```

The development-EER-selected checkpoint is saved to `runs/tcse_seed42/best.pt`. Use a fresh output directory for each run. Controlled input-feature recipes are described in [configs/README.md](configs/README.md).

<details>
<summary><b>Paper training configuration</b></summary>

| Setting | Value |
| --- | --- |
| Sampling | Inverse binary-class frequency, with replacement; 295,024 draws/epoch |
| Loss | Two-class cross-entropy |
| Optimizer | Adam; lr `1e-4`, weight decay `1e-5`; default betas/epsilon |
| LR schedule | Multiply by 0.5 every 10 epochs; no warmup |
| Batch size | 256 for training and development; 64 for evaluation |
| Gradient clipping | Norm 5.0 |
| Selection | Lowest raw development EER; earlier model retained on exact ties |
| Stopping | Maximum 30 epochs; patience 5 |
| Initialization / precision | Seed 42 / FP32 |

Explicit CLI arguments override the JSON recipe. Changing batch size changes the training setup. Each run writes `config.json`, logs, per-epoch metrics/checkpoints, `last.pt`, and `best.pt`. `--resume` restores model and optimizer state; random streams and stopping history are not fully restored.

</details>

<details>
<summary><b>Bash training shortcut</b></summary>

```bash
DATASET_ROOT=/path/to/SRDF_AUDIO GPU=0 OUT_DIR=runs/tcse_seed42 bash scripts/train.sh
```

</details>

## 5. Evaluation

Run Full inference, then derive Strict metrics from the same utterance scores:

```bash
python -m src.eval_full \
  --checkpoint checkpoints/tcse_aasist.pt \
  --dataset_root /path/to/SRDF_AUDIO \
  --protocol data/protocol_eval.tsv.gz \
  --output_dir runs/paper_eval \
  --device auto --batch_size 64 --num_workers 4

python -m src.eval_strict \
  --scores runs/paper_eval/scores.tsv \
  --protocol data/protocol_eval.tsv.gz
```

| Output | Contents | EER unit |
| --- | --- | --- |
| `scores.tsv` | Row index, relative path, label, generator and score | — |
| `summary.json` | Metrics for the input protocol | Fraction |
| `summary_strict.json` | Full and Strict metrics | Percent |

Higher scores indicate bona fide audio: `logits[:, 0] - logits[:, 1]`. Labels are `0 = bona fide` and `1 = spoof`. Overall, Seen and Unseen EERs pool the corresponding spoof scores against all bona fide scores. The Strict slicer checks row identities and order; non-finite scores stop evaluation.

<details>
<summary><b>Strict-only evaluation and Bash shortcut</b></summary>

To evaluate Strict directly, use `data/protocol_eval_strict.tsv.gz` with `src.eval_full`; the resulting `summary.json` describes Strict. Full-to-Strict slicing must use the exact protocol used for inference. Partial debug runs do not represent benchmark results.

The Bash wrapper runs inference and slicing:

```bash
DATASET_ROOT=/path/to/SRDF_AUDIO GPU=0 EVAL_DIR=runs/paper_eval bash scripts/eval.sh
```

</details>

## 6. Project Structure

```text
SRDF/
├── assets/                   # Paper figures and resource badges
├── checkpoints/              # Bundled paper weights and metadata
├── configs/                  # TCSE and controlled feature recipes
├── data/                     # Original protocols and system mapping
├── scripts/                  # Shell entry points and checkpoint utilities
├── src/                      # Model, dataset, training and evaluation
└── tests/                    # CPU checks for model/data/evaluation
```

For local development checks:

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use SRDF, its protocols or TCSE-AASIST in your research, please cite:

```bibtex
@inproceedings{guo2027SRDF,
  title     = {{SRDF}: A Benchmark for Stereo Reconstruction Deepfake Detection},
  author    = {Guo, Xiaoxuan and Zhou, Jiayi and Xie, Yuankun and Ma, Zihan
               and Zhang, Changhao and Huang, Hengyan and Huang, Xiaoying
               and Cheng, Haonan and Ye, Long and Zhang, Qin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

## Acknowledgments and License

TCSE-AASIST builds on [AASIST](https://github.com/clovaai/aasist). We thank its authors for releasing their implementation. Adapted components retain their upstream MIT notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Code, original protocol indexes and author-provided TCSE-AASIST weights are released under the [MIT License](LICENSE). Source audio and generator assets retain their respective upstream terms; see [dataset preparation](data/DATASET_PREPARATION.md).
