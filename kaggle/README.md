# Kaggle training runbook

Use a private Kaggle Notebook and private input datasets. Never add a raw password
corpus, partition files, or generated samples to GitHub or a public Kaggle resource.

## Attach private inputs

Attach two private Kaggle Datasets in the Notebook's Input pane:

- `passsense-code`: a copy of this repository with no `private_data/` or `artifacts/`.
- `passsense-raw-private`: the approved `rockyou.txt` source.

Enable GPU in Notebook Settings, then verify it:

```python
import torch
assert torch.cuda.is_available(), "Enable GPU in Notebook Settings first"
print(torch.cuda.get_device_name(0))
```

## Copy and install code

Kaggle normally includes a CUDA-ready PyTorch build. Install the project without
dependencies so pip does not replace it with a separate large download, then install
only missing project dependencies.

```bash
!cp -r /kaggle/input/passsense-code/. /kaggle/working/PassSense
%cd /kaggle/working/PassSense
!pip install -e . --no-deps
!pip install "flwr[simulation]>=1.40,<2" "zxcvbn>=4.4,<5"
```

## Prepare temporary private partitions

Use `/tmp` for derived raw partitions. It is session-local rather than a notebook
output. Confirm available capacity with `!df -h /tmp` before starting a large run.

```bash
!python -m passsense_fl.prepare_data \
  --input /kaggle/input/passsense-raw-private/rockyou.txt \
  --output-dir /tmp/passsense-private-data \
  --partition iid \
  --max-records 500000 \
  --seed 42
```

## Train and save safe artifacts

```bash
!python -m passsense_fl.central \
  --data-root /tmp/passsense-private-data \
  --output-dir /kaggle/working/exports/central \
  --epochs 3 \
  --batch-size 256

!python -m passsense_fl.zxcvbn_baseline \
  --input /tmp/passsense-private-data/test.txt \
  --output /kaggle/working/exports/zxcvbn_summary.json

%cd /kaggle/working/PassSense
!python -m passsense_fl.federated_local \
  --data-root /tmp/passsense-private-data \
  --rounds 5 \
  --local-epochs 1 \
  --batch-size 256 \
  --client-use-gpu
!mkdir -p /kaggle/working/exports/federated
!cp artifacts/federated/final.pt /kaggle/working/exports/federated/final.pt
```

Save a private notebook version only after confirming `/kaggle/working/exports/`
contains model checkpoints and aggregate metrics only. Do not copy `/tmp/passsense-private-data`
into `/kaggle/working/`.
