# About this guide

**EARN — who gets a say on rare diseases?**
An attack study of rare-class-aware federated aggregation on a real hospital split.

A guide for the team. Written in plain language. Nothing here is a claim we have not measured —
where a result is negative, it says so.

Repository: `https://github.com/ananyac9820/fedrare` · Live site: `https://fedrare.vercel.app`

<!-- pagebreak -->

# 1. Read this first — the project in one page

Six hospitals each have photographs of skin lesions. They are not allowed to send patient
images to each other. **Federated learning** solves that: every hospital trains a copy of the
same model on its own images, sends only the maths (not the pictures), and a server averages
everyone's maths into one shared model.

The standard way to average is **FedAvg** — weight each hospital by how many images it has. That
is fine for common diseases. It is bad for rare ones.

Here is the problem in one number. In our data, **centre 2 holds 27.0% of all the rare-disease
training images but gets only 14.5% of FedAvg's weight** — a 1.87x gap. The hospital that has
actually seen the rare disease is drowned out by bigger hospitals that have not.

So we asked: **can we give a hospital a say on a disease it can show it has seen?** That is EARN
— Earned, Audited, Rare-class-aware aggregatioN. Trust is held *per disease*, earned slowly,
lost quickly, and written to a tamper-proof ledger.

**And then we asked the harder question: what if a hospital lies?** What if it claims to be the
rare-disease specialist to grab influence? That question turned out to be the real project.

**What we found.** You cannot check the claim. We tested all four ways a server could check it
and every one is closed — the signal in the model updates is *backwards*, there are not enough
other hospitals to ask, lying leaves no fingerprint on the common diseases, and checking a
hospital against its own past catches a liar without stopping one. When only one hospital holds
a disease, the information needed to verify its claim **does not exist** at the server.

That is a real result, and it is the project's contribution. Our proposed answer is to stop
trying to infer the evidence and make hospitals **declare** it once, signed and immutable, so a
lie becomes permanent and attributable instead of free.

**What is built and working right now:** the full research pipeline, a blockchain ledger, 408
pre-registered experiment runs, a second dataset from India, a public website, a one-image demo,
and a live multi-user console where you can log in as a hospital, upload cases, train, and watch
trust move.

<!-- pagebreak -->

# 2. Get it running

## 2.1 What you need first

- **Python 3.11 or newer** (we are on 3.14). Check with `python --version`.
- **Node.js 18 or newer**, for the website and the blockchain part. Check with `node --version`.
- **Git**.
- About **2 GB** of free disk, and an internet connection the first time (the dataset downloads).

No GPU is needed. Everything in the main study runs on a laptop CPU.

## 2.2 Clone and install

```bash
git clone https://github.com/ananyac9820/fedrare
cd fedrare

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

If you are on a Mac and the dataset download fails with a certificate error, run this first:

```bash
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
```

## 2.3 Check it works

```bash
python scripts/01_verify_setup.py
python -m pytest                   # 45 tests, all should pass
```

## 2.4 Run the research pipeline, in order

Each script is numbered. Run them in order the first time — later ones need what earlier ones
wrote.

```bash
python scripts/02_explore_data.py          # per-hospital counts, picks the rare classes
python scripts/05_extract_features.py      # turns every image into 1,024 numbers (~35 min CPU)
python scripts/06_gate_g0a.py              # gate G0a: does the evidence signal work?
python scripts/06b_gate_g0a_retry.py       # its one allowed retry
python scripts/07_tier_a_s1_baselines.py --no-camp-a   # gate G0b: is the baseline good enough?
python scripts/08_g0b_retry.py             # G0b retry: fine-tune the last dense block
python scripts/09_run_grid.py --grid all   # the 408-run study (~10 min, 7 CPU workers)
python scripts/10_analyse.py               # gate G1, all tables and figures
```

**Step 5 is the slow one and everything else depends on it.** It reads all 23,247 images once and
saves their features. After that, a whole 100-round federated run takes seconds, because we are
only training one small layer on saved numbers.

## 2.5 The blockchain part

```bash
cd ledger
npm install
npx hardhat test                   # the contract's own tests
npx hardhat run scripts/measure.js # replays real EARN rounds on-chain and measures the cost
cd ..
```

## 2.6 The follow-up studies

```bash
python scripts/11_ledger_followup.py    # does a locked history actually protect anyone?
python scripts/14_fetch_dermacon.py     # download the Indian dataset
python scripts/16_extract_dermacon_features.py
python scripts/18_dermacon_earn.py      # EARN on the Indian dataset
python scripts/22_f1_concealment.py     # does rare-class F1 hide attack damage?
python scripts/26_peer_floor_proper.py  # the coverage-floor amendment
python scripts/28_fltrust_sweep.py      # how much clean data does FLTrust need?
```

## 2.7 The website

```bash
cd web
npm install
npm run sync-data                  # copies results/ into web/data/*.json
npm run dev                        # http://localhost:3000
```

The website only ever reads `web/data/*.json`. It never recomputes anything. If a number on the
site looks stale, run `npm run sync-data` again — it checks each file against its committed copy
and tells you what changed.

## 2.8 The one-image demo

Two terminals.

```bash
python demo/server.py              # http://127.0.0.1:5000
```

```bash
npm --prefix web run dev
```

Then open `http://localhost:3000/demo`. Click one of the eight held-out samples, or upload your
own photograph, and the real trained model gives a diagnosis with all eight confidences.

## 2.9 The live console — the multi-user system

Two terminals.

```bash
python server/app.py               # the API, on http://127.0.0.1:8100
```

```bash
npm --prefix web run dev -- --port 3007
```

Then open **`http://localhost:3007/console`**.

Accounts, all with the password `fedrare`:

| username | role | what it can do |
| --- | --- | --- |
| `hospital1` … `hospital6` | hospital | upload labelled cases, run a training round, see its own trust |
| `clinic` | clinic | send an image, get a diagnosis from either model |
| `admin` | admin | all of the above, plus the trust matrix, round history, and a sandbox reset |

To fill it with the six real hospitals' data so there is something to show:

```bash
python -m server.seed_demo --rounds 20
```

This loads the real training split in its real hospital grouping and runs 20 rounds. Add
`--clear` to wipe the seeded batches and start again.

<!-- pagebreak -->

# 3. What we used

## 3.1 The main dataset — Fed-ISIC2019

| the main dataset | |
| --- | --- |
| What | 23,247 dermoscopy photographs of skin lesions |
| Hospitals | 6 real ones, called centre 0 to centre 5 — the split is **real**, not invented |
| Diseases | 8 classes |
| Split | 18,597 training images, 4,650 test images |
| Source | Hugging Face mirror `flwrlabs/fed-isic2019`, 144 MB, CC BY-NC 4.0 |
| Built from | FLamby, which draws on HAM10000, BCN20000 and MSK |

**Dermoscopy** means the photograph was taken through a dermatoscope — a magnifying lens pressed
against the skin with a light. That is why the images look flat and fill the frame.

How uneven the diseases are:

| disease | share of all images |
| --- | --- |
| Melanocytic nevus | 48.7% |
| Melanoma | 18.0% |
| Basal cell carcinoma | 14.3% |
| Benign keratosis | 10.4% |
| Actinic keratosis | 3.7% |
| Squamous cell carcinoma | 2.7% |
| **Vascular lesion** | **1.09%** |
| **Dermatofibroma** | **1.03%** |

**The rare-class rule**, fixed before we used it: a class is rare if its share is below the
biggest class's share divided by 25. That cut-off is 1.949%, and exactly two classes fall under
it — Dermatofibroma and Vascular lesion. Be aware that we chose the divisor after seeing the
counts; that is written down in our deviations log rather than hidden.

And how uneven the hospitals are — training images per hospital:

| | H1 | H2 | H3 | H4 | H5 | H6 |
| --- | --- | --- | --- | --- | --- | --- |
| all cases | 9,930 | 3,163 | 2,691 | 1,807 | 655 | 351 |
| Dermatofibroma | 97 | 23 | 40 | 20 | 0 | 4 |
| Vascular lesion | 87 | 45 | 64 | 3 | 0 | 2 |

One hospital has 28 times more data than another. Hospital 5 has never seen either rare disease.

## 3.2 The second dataset — DermaCon-IN

We were asked to use an Indian dataset, so we added one.

| the second dataset | |
| --- | --- |
| What | 5,450 clinical photographs from India, 3,002 patients |
| Classes | 8 main classes, 7 usable |
| Biggest class | "Infectious Disorders", 40.9% |
| Rare classes | No Definite Diagnosis (37), Neoplasms and tumors (52), Keratanisation Disorders (72) |
| Licence | CC BY-NC-SA 4.0 |

**Important honest point:** this release does not say which hospital took each photograph. So
there is no real hospital split to use. We built one from **age bands** (called D1) plus a
near-uniform control (D0), and we label it as constructed everywhere it appears.

These are also **clinical** photographs — taken with an ordinary camera, not through a
dermatoscope — so they look nothing like the first dataset. That is useful: it is a genuinely
different test.

## 3.3 The model

- **DenseNet-121**, a standard image network, with weights pre-trained on ImageNet.
- We **freeze** it. It never learns. All it does is turn a 224x224 image into **1,024 numbers**
  that describe it.
- **Tier A** — what almost every result uses — trains only the final layer: a single linear map
  from those 1,024 numbers to 8 disease scores. That is the only thing the hospitals share.
- **Tier B** also fine-tunes the last dense block of the network. Slower, needs a GPU.

This is why the whole thing runs on a laptop. Once the features are extracted, a federated round
is a few matrix multiplications.

Training settings, fixed in advance: Adam optimiser, learning rate 5e-4, 50 local steps per
hospital per round, batch size 32, class-balanced loss.

## 3.4 The software

| part | what |
| --- | --- |
| Model and training | PyTorch, torchvision |
| Numbers and stats | NumPy, pandas, scikit-learn, SciPy |
| Figures | matplotlib, seaborn |
| Dataset download | Hugging Face `datasets` |
| Tests | pytest — 45 of them |
| Blockchain | Solidity, Hardhat, Node.js |
| Website | Next.js 16, React 19, Tailwind CSS v4, framer-motion, Recharts |
| Live console API | Flask, SQLite |

<!-- pagebreak -->

# 4. The idea

Start from what a hospital actually is in this system: a **witness**. It has seen some diseases
many times and others never. A hospital that has treated a hundred cases of a rare skin tumour
knows something no amount of data about common moles can replace.

FedAvg does not care about that. It asks one question — *how many images do you have?* — and
weights everyone by the answer. A hospital's say on **every** disease is set by its **total**
size.

Our idea was to break that single number apart:

> **A hospital should get a say on each disease separately, in proportion to what it can show it
> has actually seen of that disease — and that say should be earned over time, not claimed in a
> moment.**

Three pieces follow from that sentence.

**One: evidence, per disease.** The server needs some measure of how much hospital *k* knows
about disease *c*. Call that `e[k,c]`.

**Two: trust, earned slowly and lost quickly.** A hospital does not get influence just for
claiming evidence. Its behaviour has to stay consistent — with the other hospitals that hold the
same disease, and with its own past. Each round it agrees, trust goes up a little (+0.1). Each
round it does not, trust is halved. Ten good rounds to reach the top; two bad ones to lose most
of it.

**Three: an audit trail nobody can rewrite.** Trust only means something if the history behind it
cannot be edited after the fact. So every round's trust values and a fingerprint of the history
go into a hash-chained ledger, with a rule built into the contract: trust may never rise by more
than one step in one round. A forged jump is rejected by the chain itself.

Put together, the weight hospital *k* gets on disease *c*'s row of the model is:

```
weight[k,c] = size_share[k]  +  lambda * trust[k,c] * evidence_share[k,c]
```

capped so that no single hospital can ever own more than 50% of one disease's row. The first term
is plain FedAvg. The second is the earned bonus. That is EARN.

<!-- pagebreak -->

# 5. The gap — why this project exists

An objective is only worth having if it closes a real gap. Here are the three we found, and how
we checked each one.

## Gap 1 — knowledge does not match weight, and we measured by how much

Not an opinion. On the real hospital split:

> **Centre 2 holds 27.0% of the rare-disease training images and receives 14.5% of FedAvg's
> weight. A gap of 1.87x.**

The hospital that has seen the disease is outvoted by hospitals that have not.

## Gap 2 — the published fixes assume nobody lies

We read the rare-class-aware federated learning literature properly. The methods that exist give
more influence to whoever **appears** to hold a rare disease — and none of them checks the
appearance:

- **Camp A / reported counts** — the family our baseline stands in for. Hospitals simply report
  their class counts each round, and weight follows.
- **CELM** (2026) uses per-class probes and a class-coverage term, and says outright that it does
  not address Byzantine (malicious) clients.
- **CARE-FL / DFed-MCDA** (Neurocomputing 2026) weights by a per-class sample term and an
  inverse-frequency rarity factor; the abstract describes no attack model at all.

None of them is wrong about the problem. The gap is that **their fix is only safe where a claim
can be checked, and nobody had measured where that is.**

We measured it. A hospital holding **zero** cases of either rare disease, simply by claiming to
be a specialist, captured up to **7.4x** the weight its data size should earn it.

## Gap 3 — the usual defences break the specialist

If a hospital can lie, the obvious answer is a robust aggregation rule that throws out odd
updates. But the hospital with the rare disease **looks** odd — it is the only one pushing that
disease's row.

We tested this. On the specialist split, **Multi-Krum gives centre 2 zero percent of the rare
rows, and rare-class F1 is 0.000.** The defence against liars deletes the one honest expert.

So: the problem is real, the published fixes assume honesty, and the standard defences destroy
exactly the hospital we are trying to protect. That is the gap.

<!-- pagebreak -->

# 6. The objectives, and where each one came from

Each objective exists to close part of the gap. Nothing here was added later.

| # | objective | which gap it closes | status today |
| --- | --- | --- | --- |
| O1 | Measure, on a real hospital split, how far a hospital's rare-disease knowledge is from the weight it gets | Gap 1 | **Done.** 1.87x, reported |
| O2 | Build a mechanism that gives per-disease, earned influence instead of one size-based number | Gap 1 | **Built and tested.** Its evidence signal failed its gate — see section 8 |
| O3 | Make the trust record tamper-proof, so earned influence cannot be forged | Gap 2 | **Done and measured on-chain** |
| O4 | Attack the mechanism and every alternative, with attacks fixed in advance | Gap 2, Gap 3 | **Done.** 408 pre-registered runs |
| O5 | Test whether the findings survive on a second, different dataset | generalisation | **Done** on DermaCon-IN; one finding reversed, reported |
| O6 | Report honestly where rare-class aggregation can be made safe, and where it cannot | Gap 2 | **Done.** This is now the main contribution |

## One word in the aim changed, and nothing else

The title and the objectives are unchanged. What shifted is the claim we make at the end:

- **Before:** *"EARN makes rare-class aggregation safe."*
- **Now:** *"Coverage determines whether rare-class aggregation can be made safe. We establish
  where the boundary is, and what must be added to cross it."*

This is not a retreat dressed up. Every negative result we have is direct evidence for the second
statement, where it was a shortfall against the first. **Nothing is retracted — the failed gates
stand exactly as recorded.**

"Coverage" means *how many hospitals hold a given disease*. In our data: **6, 6, 3, 3, 5, 4, 3,
2**. For the rarest disease, only two hospitals can vouch for anything. In the specialist
scenario, one.

<!-- pagebreak -->

# 7. The flow — how the whole thing works, end to end

## 7.1 The picture

```
  23,247 photographs, 6 hospitals
            |
            v
  [ 1 ] frozen DenseNet-121        each image -> 1,024 numbers
            |                       done once, saved to disk
            v
  [ 2 ] split into S1 / S2         who holds what
            |
            v
  +-------------------------------------------------+
  |  one federated round, repeated 40-100 times     |
  |                                                  |
  |   [ 3 ] every hospital trains the small head     |
  |         locally, 50 steps, on its own features   |
  |             |                                    |
  |   [ 4 ] attacks fire, if this run has one        |
  |             |                                    |
  |   [ 5 ] the server merges the updates with       |
  |         ONE aggregation rule                     |
  |             |                                    |
  |   [ 6 ] EARN only: evidence -> holders ->        |
  |         coverage -> agreement -> trust ->        |
  |         per-disease weights -> ledger            |
  +-------------------------------------------------+
            |
            v
  [ 7 ] score on the 4,650 held-out test images
            |
            v
  [ 8 ] results/*.csv  ->  docs/results/  ->  web/data/*.json  ->  the website
```

## 7.2 Step by step

**Step 1 — images become numbers.** Every photograph goes once through the frozen DenseNet-121 and
comes out as 1,024 numbers. These are saved. The images are never needed again. This is the only
slow part, and it is why the rest is fast.

**Step 2 — who holds what.** Two splits:

- **S1** is the real one: the six hospitals exactly as the dataset has them.
- **S2** is constructed: we move 90% of the other hospitals' rare images into centre 2, so one
  hospital is the sole specialist. This is the hard case — coverage 1. We disclose that it is
  constructed everywhere it appears.

**Step 3 — local training.** Each hospital takes the current shared model, trains it for 50 steps
on its own features, and computes the difference between what it ended with and what it started
with. That difference — the **update** — is the only thing it sends.

**Step 4 — attacks.** If the run is an attacked one, one hospital's update is tampered with before
it is sent. The four attacks are described in section 8.1.

**Step 5 — the server merges.** One rule per run. Every rule has the same interface, so they are
directly comparable:

| rule | what it does |
| --- | --- |
| FedAvg | weighted average by data size |
| Clipped FedAvg | same, after shrinking any update longer than the median length |
| Krum / Multi-Krum | pick the one (or few) updates closest to all the others; discard the rest |
| Trimmed mean | drop the highest and lowest values before averaging |
| Coordinate median | take the middle value of each number |
| Camp A | weight by the class counts hospitals report |
| FLTrust | score each update against one the server computes on its own clean data |
| **EARN** | ours — see step 6 |

**Step 6 — what EARN does inside one round.** This is the heart of it:

1. **Clip.** Shrink any update longer than the median, so one hospital cannot shout.
2. **Evidence.** Get `e[k,c]`, a number for how much hospital *k* knows about disease *c*.
3. **Holders.** Hospital *k* is a *holder* of disease *c* if `e[k,c] > 19.5` — in practice,
   if it holds 20 or more cases. Only holders can move at all.
4. **Coverage.** `n(c)` is how many holders disease *c* has. Peer confidence is
   `p(c) = (n(c) - 1) / 4`, clipped to the range 0 to 1. Many holders means `p` is near 1; two
   holders means `p` is 0.25; one holder means `p` is 0.
5. **Agreement.** For each holder:
   `agreement = p(c) x (how well its update matches the other holders')
              + (1 - p(c)) x (how well it matches its own locked history)`.
   **Read that line carefully — it is the whole story of the project.** When many hospitals hold a
   disease, you are judged against them. When one or two do, you are judged against *yourself*.
6. **Trust.** Agreement at or above 0.5 means trust goes up 0.1. Below means trust is halved.
7. **Weight.** `weight[k,c] = size_share[k] + lambda x trust[k,c] x evidence_share[k,c]`, capped
   so nobody owns more than 50% of a row.
8. **Ledger.** Trust, coverage and a hash of the history are committed to the chain, which
   rejects any trust rise bigger than one step.

**Step 7 — scoring.** The merged model is tested on 4,650 held-out images no hospital trained on.
We report **balanced accuracy** (average over the 8 diseases, so rare ones count as much as
common ones), **rare-class macro-F1**, and — since one of our own findings is that F1 can move
the wrong way — **rare-class recall** alongside it.

**Step 8 — out to the site.** Results are written as CSV and JSON, copied into `docs/results/`,
then synced into `web/data/` and read by the website. The site never computes anything.

## 7.3 How the other pieces hang off that

**The ledger** (`ledger/EarnLedger.sol`) is a real Solidity contract. We replayed **2,400 actual
EARN rounds** on a local Hardhat chain: about **184,000 gas** and **1.1 milliseconds** per round,
and a forged trust boost was **rejected in every single run**.

**The website** (`web/`) is a Next.js site with nine pages — Home, Flow, Problem, Method, Results,
Study, Indian data, Ledger, Status. It reads only the synced JSON.

**The demo** (`demo/`) is a small Flask server with the real trained model behind it, and a page
where you click a held-out image or upload your own and get a diagnosis.

**The live console** (`server/` + `web/src/components/console/`) is the multi-user system. It
reuses the research pipeline unchanged — the same feature extractor, the same local training, the
same EARN — so what it demonstrates is the real machinery, not a copy that might drift.

<!-- pagebreak -->

# 8. What we actually found

## 8.1 The attacks

| name | what the attacker does |
| --- | --- |
| **A1 sudden expert** | A hospital with **no** rare cases suddenly claims to be the specialist and rewrites its rare rows |
| **A2 sleeper** | Behaves honestly for 15 rounds, builds trust, then turns |
| **A3 scaling** | Multiplies its update to overpower everyone |
| **A2s specialist sleeper** | The **real** sole specialist behaves honestly, then turns — the worst case |

## 8.2 The pre-registered gates

Every gate had its pass condition written down before the result existed, and each was allowed
exactly one retry.

| gate | what it asked | result | verdict |
| --- | --- | --- | --- |
| **G0a** | Does the evidence signal rank hospitals' true counts? (Spearman >= 0.7) | **-0.210**; retry **-0.463** | **Failed** |
| **G0b** | Is the baseline model good enough? (balanced accuracy >= 0.45) | 0.415; retry (fine-tune last block) **0.535** | **Passed on retry** |
| **G1** | Is the problem real under attack, by three joint conditions? | each condition met on one split but never all together | **Failed** |
| **G2** | Does EARN work? | not evaluable, because G0a failed | — |
| **DG0** | Indian data: is the baseline usable? (>= 0.40) | **0.4082** | **Passed, narrowly** |
| **DG2** | Indian data: does EARN help the specialist? | 2 of 3 conditions met | **Not cleared** |
| **G0c** | Does a probe-based evidence signal work? | **-0.510**, and forgeable | **Not passed** |

Because G0a failed, the project moved — as the design document itself prescribed — to **Fallback
F1**: an empirical attack study rather than a validated new method. EARN is fully built and was
run using an **oracle** evidence signal (we hand it the true counts), always clearly labelled as
exploratory.

## 8.3 The main study — 408 runs, 3 seeds, all pre-registered

1. **The weight gap is real.** 27.0% of the rare images, 14.5% of the weight. **1.87x**.
2. **Reading evidence from model updates backfires.** A hospital that has never seen a disease
   moves that disease's row the *most*. Weighting by that signal gives the real specialist **less**
   say than plain FedAvg (12.6% against 14.5%) and lowers rare F1 (0.558 against 0.592).
3. **Honest counts help; claimed counts are exploitable.** Weighting by reported counts is the
   best method when nobody attacks (rare F1 **0.605**). Under attack, a liar captures about
   **7.4x** its fair weight and rare F1 collapses to **0.33**.
4. **The sleeper is the worst attack.** It cuts FedAvg's rare F1 from **0.592 to 0.286**.
   Median-norm clipping recovers most of it (**0.538**).
5. **Robust filters can erase a lone specialist.** Multi-Krum gives centre 2 **0%** of the rare
   rows; rare F1 **0.000**.
6. **EARN on an oracle signal does not meet its conditions.** On S1 honest hospitals' rare-row
   updates agree too weakly, so nobody earns trust. On S2 the history check rewards *consistency*,
   so the A1 attacker earns **full** trust.
7. **The ledger works as a constraint.** 2,400 rounds on-chain, ~184k gas, ~1.1 ms, forged boosts
   always rejected.
8. **The lock detects but does not protect.** When the specialist itself turns, the locked history
   drives its trust from 1.00 to 0.06 within four rounds — and rare F1 still collapses from 0.589
   to 0.018. **Detection is not protection.**

## 8.4 What the follow-up studies added

- **A scale-relative holder threshold was rejected** by the very condition written to catch it: a
  hospital with no rare images went from 4.8% to **20.7%** of the rare rows. A threshold of "above
  average" is one a liar can clear by claiming, because the claim *is* the evidence.
- **Two full searches for a better evidence signal found nothing usable.** Ten definitions, three
  seeds. Best faithful candidate: **+0.391 ± 0.034**, against a bar of 0.7. One candidate seemed to
  reach +0.448 — until we compared each hospital against the other five instead of a group
  containing itself, and it fell to **-0.020**. It was measuring hospital *size*, not knowledge.
- **The Tier B confirmation was underpowered, and we say so.** The effect it looked for was
  **-0.074**; the honest run's own metric swung **-0.085** over the same rounds with no attack at
  all. You cannot detect an effect smaller than the noise. The right reading is *"this test could
  not answer the question"*, not *"the attack is harmless"*.
- **A finding that did not replicate, reported as such.** On Fed-ISIC2019, selection rules
  disagreed with F1 about attack damage 26.9% of the time and averaging rules never did. On
  DermaCon-IN it **inverted**. The original result is now labelled dataset-specific and carries a
  banner saying so.
- **The coverage floor stops outsiders and is powerless against the insider.** Against A1 it cut
  the attacker's capture from 0.263 to 0.037. Against the **specialist sleeper** it moved the
  number **not at all** — 0.500 to 0.500.
- **FLTrust needs clean rare examples, and without them it suppresses rare classes.** With no rare
  examples at the server, its rare-class recall under attack is **0.000 in all three seeds**
  against FedAvg's 0.436 — and **0.091 with no attack at all**. The rest of that sweep was
  confounded by our own design error, and we withdrew the headline rather than publish it.

## 8.5 The boundary result — the project's real contribution

There are four ways a federated server could check "do you really hold this disease?". We tested
all four.

| channel | what it is | why it is closed |
| --- | --- | --- |
| **1. Infer from the update** | Read the holdings out of the maths the hospital sends | The signal is **backwards** (-0.21). Ten replacements tried; best is 0.391 against 0.7 |
| **2. Ask the other hospitals** | Peer agreement | Works when several hold it. For the rarest class, **two** hospitals can vouch. In the specialist case, **one**. There is nobody to ask |
| **3. Look for collateral damage** | A lie about rare images should mark the common classes | It does not. Rare F1 **-0.247** under the sleeper, common F1 **+0.010**. Relabelling 40 rare images is invisible against 2,242 test images |
| **4. Check against its own past** | What EARN does, with the history locked | Detects a liar, does not stop one. And a hospital that lies **consistently** passes a consistency check by definition |

> **At coverage 1, a rare-class claim cannot be verified through any channel available to a
> federated server. It is not that our method failed to verify it — the information is not there
> to be had.**

## 8.6 What we propose instead: attestation

If evidence cannot be inferred and cannot be verified, it has to be **declared** — and then the
design question becomes how to make a declaration *accountable* rather than free.

Each hospital declares its per-class counts **once, at enrolment**. The declaration is signed and
committed to the ledger EARN already has. It cannot be revised. Trust then audits behaviour
against that fixed declaration over time.

| | Camp A today | attested declaration |
| --- | --- | --- |
| who states the evidence | the hospital, every round | the hospital, **once** |
| can it be revised | yes, silently | **no** — immutable |
| is it attributable | no | **yes**, signed and timestamped |
| cost of a false claim | none | a permanent, auditable record |

This also answers a fair criticism of the blockchain — that it looked like an expensive accessory.
Under this design it is the only thing that makes a declaration safe to use.

**What attestation does not solve, stated plainly:** a hospital that declares falsely at enrolment
and then behaves consistently with its own lie **will pass**. Trust audits consistency, not truth,
and a consistent liar is consistent. It also needs something outside the training loop — a
registry figure, an ethics submission, an institutional signature — so it is a governance
mechanism, not a purely technical one.

The honest claim is narrow: **attestation converts an unverifiable inference problem into an
accountable declaration problem. It does not make rare-class weighting safe. It makes the unsafe
part visible, attributable, and bounded.**

<!-- pagebreak -->

# 9. The live console, and what it demonstrates

The console is the project you can click. It reuses the research code unchanged.

**Hospital** — drag in labelled cases, submit them, run a federated round with EARN or FedAvg,
then see *Trust & influence*: trust per disease, share of the data, and the actual say on the rare
rows with a marker showing what plain averaging would have given.

**Clinic** — drop an image, choose which model examines it, get the diagnosis with all eight
probabilities.

**Admin** — data per hospital, the full **trust matrix** (hospitals x diseases), round history,
and a guarded sandbox reset.

## What the seeded data shows, honestly

Seeding loads the real training split in its real hospital grouping and runs 20 rounds. The
result is **not** a tidy story of trust rising for everyone, and that is the point.

Most of the trust matrix sits near zero. On a disease many hospitals hold, the peer check
dominates — and real hospitals disagree enough that trust never accumulates.

The one cell that reaches **1.00** is Hospital 4 on squamous cell carcinoma, a disease with only
**two** holders. With so few, the peer check nearly vanishes and the hospital climbs by agreeing
with its own history. The matrix has a **Holders** row along the bottom so you can read that
connection straight off the table.

That cell is the boundary result, visible on screen. It is worth pointing at in a presentation.

## The safety line

The console can never move a published number. It reads the study checkpoint **once** to seed its
own model and never writes it. Everything it produces — its model, rounds, trust, uploads — lives
in `server/sandbox/`, which is gitignored. Verified: published balanced accuracy reads **0.4166**
before and after sandbox training.

<!-- pagebreak -->

# 10. How we work — the rule that matters most

**Every experiment is written down before it is run.**

`docs/DEVIATIONS.md` is an append-only log. Before any experiment, a `D` entry records what will
be run and exactly what counts as pass and fail. Afterwards, an `R` entry records what happened —
whatever happened. There are more than thirty entries. Nothing is edited after the fact.

Why this matters: it is what lets us say "G0a failed" instead of quietly moving the bar. When a
threshold or metric is chosen after seeing data, the entry says **POST-HOC** and the result is
reported next to the pre-registered one, never in place of it.

**Three things we will not do**, and you should not either:

1. **Do not re-score a failed gate** using a later finding. If a new idea deserves testing, it
   gets a **new** gate with a **new** bar, written down first.
2. **Do not report a result without the condition it was tested against.** "Better" is meaningless
   without the bar.
3. **Do not inflate a handful of cases into a systematic result.** If something happens in 4 runs
   out of 300, say so.

## The honest limitations, in one place

- **EARN is not validated.** Its evidence signal failed G0a. All EARN results use an oracle
  signal and are labelled exploratory.
- **Almost everything is Tier A** — a classifier head on frozen features. The Tier B confirmation
  was run and was underpowered.
- **S2 is constructed**, and disclosed everywhere.
- **The rare-class rule was chosen after seeing the counts.**
- **The Indian dataset has no real hospital split**; ours is built from age bands.
- **BOBA is not applicable as specified** with 6 clients and 8 classes.
- **Design doc correction:** it assumed common diseases have 5-6 holders. On the real counts,
  basal cell carcinoma and actinic keratosis have 3, and squamous cell carcinoma has 2.

<!-- pagebreak -->

# 11. Map of the repository

```
configs/default.yaml       dataset and training settings
src/data/                  loading, saved features, the S1 and S2 splits
src/federated/             the aggregation interface, FedAvg, robust rules, Camp A, EARN,
                           and the Tier A training loop
src/attacks/attacks.py     A1 sudden expert, A2 sleeper, A3 scaling
src/ledger/chain.py        the in-memory hash chain with the trust-step rule
src/experiments/grid.py    the pre-registered experiment grid
src/models/densenet.py     the frozen DenseNet-121 feature extractor

scripts/                   numbered entry points — run them in order
tests/                     45 unit tests
ledger/                    EarnLedger.sol, Hardhat tests, on-chain replay

demo/                      the one-image demo: Flask server + 8 held-out samples
server/                    the live console API (Flask + SQLite) and the seeder
web/                       the Next.js site and the console UI
docs/                      DEVIATIONS.md, the design note, results, figures, paper draft
```

`results/` and `data/` are gitignored. The outputs that matter are copied into `docs/results/`
and into the site's `web/data/`.

## Where to look first, by job

| if you are... | start here |
| --- | --- |
| understanding the science | `docs/DEVIATIONS.md`, then `docs/DESIGN_NOTE_attestation.md` |
| changing an aggregation rule | `src/federated/` — every rule shares one interface |
| changing EARN itself | `src/federated/earn.py`, and read its docstring first |
| adding an experiment | write the `D` entry in `docs/DEVIATIONS.md` **first**, then `src/experiments/grid.py` |
| working on the website | `web/src/app/` for pages, `web/scripts/sync-results.mjs` for data |
| working on the console | `server/app.py` for the API, `web/src/components/console/` for the UI |

<!-- pagebreak -->

# 12. Glossary

**Federated learning** — many parties train one model together without sending each other their
data. Only the maths moves.

**FedAvg** — the standard merge: average everyone's update, weighted by how much data they have.

**Round** — one cycle: everyone trains locally, the server merges, the shared model updates.

**Update** — the difference between the model a hospital ended with and the one it started with.
This is all it sends.

**Client / centre / hospital** — the same thing in this project.

**Rare class** — here, Dermatofibroma and Vascular lesion. About 1% of images each.

**Coverage** — how many hospitals hold a given disease. **The single most important idea in this
project.** High coverage means you can ask the peers. Coverage 1 means there is nobody to ask.

**Holder** — a hospital with at least 20 cases of a disease. Only holders can earn trust on it.

**Specialist** — the one hospital that holds nearly all of a rare disease. Split S2 constructs
this situation on purpose.

**Evidence** — the server's estimate of how much a hospital knows about a disease.

**Oracle evidence** — we hand EARN the true counts instead of estimating them. Used because the
estimate failed its gate. Always labelled exploratory.

**Trust** — a number from 0 to 1 per hospital, per disease. Up 0.1 on agreement; halved on
disagreement.

**Balanced accuracy** — accuracy averaged over the 8 diseases so rare ones count as much as
common ones.

**Macro-F1** — F1 averaged over classes. **Recall** — of the real cases of a disease, how many the
model caught. We report both, because we found F1 can move opposite to real damage.

**Spearman correlation** — does ranking A match ranking B? 1 is perfect, 0 is none, -1 is exactly
backwards. G0a needed 0.7 and got -0.21.

**Byzantine client** — a participant that may do anything, including lie.

**Gate** — a pass/fail condition fixed before the result exists.

**Pre-registration** — writing down what you will run and what counts as success, before running
it.

**Tier A / Tier B** — Tier A trains only the final layer on frozen features. Tier B also
fine-tunes the last block of the network.

**Ledger** — the tamper-proof record of trust over time. Hash-chained, with a rule that trust
cannot jump.

<!-- pagebreak -->

# 13. Where it stands, and what is left

## Done and working

- The full Tier A pipeline, 408 pre-registered runs across 3 seeds
- EARN, built and unit-tested, run on an oracle signal and labelled exploratory
- The blockchain ledger, measured on-chain over 2,400 real rounds
- Two full evidence-signal searches, a probe-based gate, and a coverage-floor amendment
- A second dataset (DermaCon-IN) with its own pre-registered gates
- The boundary result: all four verification channels tested and closed
- The attestation design note, with its test and pass/fail bar written in advance
- The public website, the one-image demo, and the live multi-user console

## Not done

- **The attestation experiment itself.** Pre-registered in the design note: split S2, four
  attacks, three seeds, 100 rounds, about 24 runs and two to three hours on a laptop. Waiting on
  the supervisor's view of the note before any compute is spent.
- **A properly designed FLTrust root-set sweep.** The first one was confounded by our own error
  — carving the server's root set out of the training pool removed up to 26% of all rare training
  data from the clients. The fix is to hold out one fixed pool once and vary only how much of it
  the server uses.
- **A Tier B re-run with enough power** — recall rather than F1, three seeds, a longer post-turn
  window. Roughly 6 GPU hours.
- **Paper reframing**, to lead with the attack study and the boundary result rather than with
  EARN.

## A prediction we have written down in advance

The attestation test is expected to **fail** against a *consistent* liar — a hospital that
declares false counts at enrolment and then behaves exactly as that declaration implies.

We wrote that down before running it so the result cannot later be presented as a surprise. It is
the honest boundary of what the mechanism can do.
