# Start here

This is **EARN** — federated learning across six real hospitals for rare skin-disease
diagnosis, and an attack study of what happens when a hospital lies about what it holds.

**The full explanation is `docs/PROJECT_GUIDE.pdf` (26 pages, plain language).** Read that
first if you want to understand the project. This file is just how to get it running.

---

## What you need

- **Python 3.11+** — check: `python --version`
- **Node.js 18+** — check: `node --version`
- **Git** (only if you are cloning rather than using the zip)

No GPU. Everything here runs on a laptop.

---

## Setup — do this once

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

Check it worked:

```bash
python -m pytest
```

45 tests should pass.

---

## The three things you can run straight away

Each needs **two terminals**. In every terminal, activate the virtual environment first
(`source .venv/bin/activate`).

### 1. The research website

```bash
cd web
npm install
npm run dev
```

Open **http://localhost:3000**. Nine pages covering the problem, the method, every result,
the attack study, the Indian dataset and the ledger. It reads saved JSON only — it never
recomputes anything, so it works with no setup beyond `npm install`.

### 2. The one-image demo

Terminal 1:

```bash
python demo/server.py
```

Terminal 2:

```bash
npm --prefix web run dev
```

Open **http://localhost:3000/demo**. Click one of the eight held-out sample images, or
upload your own photo of a skin lesion, and the real trained model gives a diagnosis with
all eight confidences.

### 3. The live multi-user console

Terminal 1:

```bash
python server/app.py
```

Terminal 2:

```bash
npm --prefix web run dev -- --port 3007
```

Open **http://localhost:3007/console**. Sign in as a hospital, a clinic, or the admin.

| username | password | role |
| --- | --- | --- |
| `hospital1` … `hospital6` | `fedrare` | upload labelled cases, run a training round, see your trust |
| `clinic` | `fedrare` | send an image, get a diagnosis |
| `admin` | `fedrare` | all of it, plus the trust matrix and round history |

---

## The data pack — optional, but it unlocks a lot

Everything above works without it. Two things do **not**:

- the console's accuracy numbers (they show as `—`)
- filling the console with the six real hospitals' data

Both need the extracted image features, which are too big for the repository (114 MB).

**If you were given `fedrare-data-pack.zip`,** unzip its three files into `data/features/`
so you end up with:

```
data/features/fed_isic2019_densenet121_train.npz
data/features/fed_isic2019_densenet121_test.npz
data/features/fed_isic2019_densenet121.json
```

**If you were not,** build them yourself — this downloads the dataset (144 MB) and takes
about 35 minutes on a laptop CPU:

```bash
python scripts/05_extract_features.py
```

Then you can fill the console with real data and run 20 training rounds:

```bash
python -m server.seed_demo --rounds 20
```

Add `--clear` to wipe the seeded batches and start again.

---

## The full research pipeline

Only needed if you are reproducing the study. Run in order — later scripts need what
earlier ones wrote.

```bash
python scripts/02_explore_data.py
python scripts/05_extract_features.py
python scripts/06_gate_g0a.py
python scripts/06b_gate_g0a_retry.py
python scripts/07_tier_a_s1_baselines.py --no-camp-a
python scripts/08_g0b_retry.py
python scripts/09_run_grid.py --grid all
python scripts/10_analyse.py
```

The blockchain part needs Node.js:

```bash
cd ledger
npm install
npx hardhat test
npx hardhat run scripts/measure.js
cd ..
```

---

## If something goes wrong

| what you see | what to do |
| --- | --- |
| `ModuleNotFoundError` | The virtual environment is not active. Run `source .venv/bin/activate` |
| The console says "server unreachable" | `python server/app.py` is not running, or not on port 8100 |
| Accuracy numbers show `—` | You need the data pack — see above |
| `missing data/features/...` from the seeder | Same — you need the data pack |
| Certificate error on macOS when downloading the dataset | `export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")` |
| A port is already in use | Something else is on 3000/3007/8100. Stop it, or pass `--port` to the `npm` command |

---

## One rule, if you are going to add an experiment

**Write down what you will run, and what counts as pass and fail, before you run it.**

That goes in `docs/DEVIATIONS.md`, which is append-only. It is the reason this project can
say "this gate failed" instead of quietly moving the bar. Section 10 of the PDF explains
why it matters.

---

## Where things live

```
docs/PROJECT_GUIDE.pdf   the whole project explained - read this first
docs/DEVIATIONS.md       every experiment, pre-registered, with its result
src/federated/           the aggregation rules, including EARN
scripts/                 numbered entry points - run in order
server/                  the live console's API
web/                     the website and the console UI
demo/                    the one-image demo
ledger/                  the Solidity contract and its tests
```
