# The live system

An input/output console on top of the research pipeline: hospitals submit labelled cases and
train together, clinics send an image and get a diagnosis, an administrator sees all of it.

```bash
python server/app.py            # the API, on http://127.0.0.1:8100
npm --prefix web run dev -- --port 3007
```

Then open **http://localhost:3007/console**.

## Accounts

Seeded on first run, all with the password `fedrare`:

| username | role | can |
| --- | --- | --- |
| `hospital1` … `hospital6` | hospital | submit labelled cases, run a round, see their own trust and influence |
| `clinic` | clinic | diagnose an image on either model, see their own history |
| `admin` | admin | everything, plus the trust matrix, round history and a sandbox reset |

These are demonstration credentials with known passwords, and the API has no TLS or rate
limiting. It is built to run on one machine, not to be exposed.

## Seeding the six real hospitals

An empty console shows nothing, so there is a seeder that fills it with the real thing:

```bash
python -m server.seed_demo --rounds 20     # seed, then run 20 EARN rounds
python -m server.seed_demo --clear         # throw the seeded batches away and reseed
```

It takes Fed-ISIC2019's **training** split in its real hospital grouping - centre 0 becomes
Hospital 1, centre 1 becomes Hospital 2, and so on - and splits each hospital's cases into
three batches. Nothing is rebalanced, resampled or invented, so the class mix each hospital
gets is the one it really has:

| | H1 | H2 | H3 | H4 | H5 | H6 |
| --- | --- | --- | --- | --- | --- | --- |
| cases | 9,930 | 3,163 | 2,691 | 1,807 | 655 | 351 |
| Dermatofibroma | 97 | 23 | 40 | 20 | 0 | 4 |
| Vascular lesion | 87 | 45 | 64 | 3 | 0 | 2 |

The test split is never used for seeding: it is what the sandbox model is scored against, so
seeding from it would make every number in the console a lie.

One thing the seeded batches are not: real uploads. The source images are not on this
machine, so a seeded batch carries only the features the study extracted once, plus a note
saying where it came from. The console shows that note. A batch uploaded through the UI is
the real thing, image files and all.

## What is kept apart from the research

The published numbers are read-only here. The console reads
`models/tier_a_s1_fedavg_head.pt` once to seed its own model and never writes it; everything
the console produces - its model, its rounds, its trust, the uploads - lives in
`server/sandbox/`, which is gitignored. Nothing in `results/` or `web/data/` is touched, so a
sandbox round cannot move a number that appears in the paper.

## How a round works

1. A hospital uploads labelled images. They are turned into 1,024-d features by the same
   frozen DenseNet-121 the study used, and only the features take part in training.
2. The class counts in that upload are the hospital's **declaration**.
3. On a round, every hospital with data trains the shared head locally, and the updates are
   merged by EARN (or FedAvg, for comparison).
4. EARN scores each hospital's agreement with its peers and with its own locked record, and
   trust rises slowly, falls fast, and buys influence on the diseases it holds.
5. The result is scored on the held-out test split and written to the console database.

A hospital declaring its counts and being audited against them over rounds is the attested
evidence design in `docs/DESIGN_NOTE_attestation.md`, running for real.

## Things worth knowing before a demonstration

- **Trust starts at zero and needs 20 cases of a class.** That is the holder threshold the
  study pre-registered, so a hospital that has uploaded five cases will show zero trust. This
  is the mechanism working, not a fault, and the console says so on screen.
- **Trust rises 0.1 only in a round where the hospital agrees**, and halves in one where it
  does not, so it can sit at zero for a long time. On the seeded data most of the matrix does
  exactly that: on a disease that many hospitals hold, the peer check dominates and real
  hospitals disagree too much for trust to accumulate. The one cell that reaches 1.00 is
  Hospital 4 on squamous cell carcinoma - a disease with only **two** holders, where the peer
  check nearly vanishes and a hospital climbs by agreeing with its own history. That is the
  weakness `docs/DESIGN_NOTE_attestation.md` is about, visible on screen, and the trust
  matrix's `Holders` row is there so the connection can be read straight off the table.
- **The model learns what you feed it.** Uploading images whose labels do not match their
  content will degrade the sandbox model, exactly as it should.
- **Resetting the sandbox** (admin → Overview → Danger zone) clears the model and the round
  history and leaves the uploads and the published study alone.
