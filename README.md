# PassSense FL baselines

This repository implements only the first three approved predictors:

- `zxcvbn` as a rule-based baseline;
- a centralized character-level LSTM; and
- a five-client federated LSTM trained with Flower FedAvg.

Differential privacy, canaries, and guess-number Monte Carlo tables are intentionally
not included yet. A local Streamlit demonstration interface is included; it reports
zxcvbn estimates and LSTM predictability rather than claiming LSTM guess ranks.

## Safety boundary

Do not put a password corpus in Git, notebook output, exception messages, dashboards, or test fixtures. The code reads private line-delimited files but emits only aggregate metrics. Use only faculty-approved public research data under its applicable terms.

Expected private layout (ignored by Git):

```text
private_data/
  train.txt                 # centralized training corpus
  val.txt                   # global validation corpus
  test.txt                  # global held-out corpus
  client_01.txt ... client_05.txt   # federated client partitions
```

Each line is one approved input record. Inputs are filtered to printable ASCII characters with lengths 4-30. Invalid rows are silently skipped and only aggregate counts are returned.

## Setup

Use Python 3.11+ and a fresh virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Run the baselines

### 1. Prepare data safely

Start from one faculty-approved, line-delimited source file stored outside Git. The
following command filters it, retains frequencies, prevents a repeated value appearing
in more than one global split, and creates five non-IID client files:

```bash
passsense-prepare \
  --input /secure/path/approved_corpus.txt \
  --output-dir private_data \
  --partition non_iid \
  --max-records 100000 \
  --seed 42
```

The output directory must be new or empty. `manifest.json` reports aggregate counts,
filtering results, split sizes, client sizes, seed, and source digest without exposing
any raw records. For the federated control experiment, run the same source and seed
into another new directory with `--partition iid`.

`--max-records` is the recommended local smoke-test mode. It uses deterministic
reservoir sampling: the whole source is scanned, but only the requested number of
accepted rows is retained. This avoids the frequency bias that comes from simply taking
the first N lines of a source file. Omit it only for a full-corpus preparation run.

### 2. Train centralized LSTM

Centralized LSTM:

```bash
passsense-central --data-root private_data --epochs 5 --batch-size 256
```

### 3. Evaluate zxcvbn

zxcvbn on the global test split:

```bash
passsense-zxcvbn --input private_data/test.txt --output artifacts/zxcvbn_summary.json
```

### 4. Train the federated LSTM

Flower FedAvg simulation (five clients):

```bash
passsense-federated-local --data-root private_data --rounds 2 --local-epochs 1 --batch-size 32
```

This local runner uses the already-active virtual environment and defaults simulated
clients to CPU. It avoids Flower CLI's separate app runtime, which can otherwise
re-download large CUDA packages for a small local smoke test.

The Kaggle Ray + GPU worker combination has shown native PyTorch worker crashes in
this project environment. Use the default CPU simulation for the verified federated
run unless a separate GPU validation run succeeds on the exact environment. A run is
valid only when every round reports `Received 5 results and 0 failures`; incomplete
runs are intentionally refused and must not be used as model artifacts.

Use a small approved development corpus first. `artifacts/` contains checkpoints and aggregate JSON metrics; it is also ignored by Git.

## Validation rules

- Tune architecture and stopping criteria using `val.txt`, never `test.txt`.
- Ensure train, validation, and test inputs are disjoint before training.
- Keep the same vocabulary, preprocessing rules, and held-out test split across all three baselines.
- Record package versions, seed, source approval, and partition manifest outside the repository.

## Local scoring API

The project includes a local-only FastAPI service for the smoke-test checkpoints. It
binds to `127.0.0.1`, disables access logs, stores no submitted passwords, and is not
intended for public deployment. Start it after training the centralized and federated
smoke-test models:

```bash
passsense-api --port 8000
```

In another terminal, check the service without sending a password:

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/models
```

`POST /api/score` returns a zxcvbn estimate plus LSTM predictability values. The LSTM
values are not password ranks yet; each model needs a separately generated Monte Carlo
guess table before the API can make rank or estimated-guess claims.

## Local Streamlit demonstration

The Streamlit interface exposes one demo-password field and three result cards. It
loads only trusted local checkpoints, clears the input after submission, and does not
intentionally write the submitted text to a file, database, or application log. Do
not enter real passwords.

After activating the virtual environment, start it with the valid central checkpoint:

```bash
export PASSENSE_CENTRAL_CHECKPOINT="$PWD/artifacts/central/best.pt"
streamlit run passsense_fl/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The federated card loads a checkpoint from a complete
five-client run at `artifacts/federated/final.pt`, or from the path set in
`PASSENSE_FEDERATED_CHECKPOINT`. Never point it at an incomplete run.
