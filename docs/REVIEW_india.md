# External review: the project read as an Indian examiner would read it

*Written 7 November 2026, after the Indian centre was added to the live system. This is a
critique, not a result. Nothing in it re-scores a pre-registered gate, and the two pieces of
new analysis in it (the skin-tone distribution and the taxonomy-coverage count) are
**descriptive statistics of a dataset**, not experiments — they have no pass/fail bar and are
not entered in `DEVIATIONS.md` as gates.*

---

## 1. The short version

The engineering is good and the discipline is unusually good. The pre-registration log,
the willingness to publish failed gates, and the boundary result are all above what a
project at this level normally shows.

The weakness is not technical. It is that **a project submitted in India, about diagnosing
skin disease, contains almost no Indian patients, almost no Indian skin, and almost none of
the diseases Indian dermatology clinics actually see.** That is the first question in the
viva, and the answer cannot be "we added an Indian dataset" — because the Indian dataset,
on inspection, barely fits.

The good news is that this is fixable in presentation rather than in compute, and the
evidence needed is already in the repository.

---

## 2. What is given

Measured, not asserted. All of it is in the console's **Hospitals** tab.

| | hospital | source | where | modality | cases |
| --- | --- | --- | --- | --- | --- |
| 1 | Hospital Clínic de Barcelona | BCN_20000 | Barcelona, Spain | dermoscopy | 9,930 |
| 2 | Medical University of Vienna | HAM10000 / vidir_molemax | Vienna, Austria | dermoscopy | 3,163 |
| 3 | Medical University of Vienna | HAM10000 / vidir_modern | Vienna, Austria | dermoscopy | 2,691 |
| 4 | Medical University of Vienna | HAM10000 / rosendahl | Vienna, Austria | dermoscopy | 1,807 |
| 5 | **not stated** | MSK | **not stated** | dermoscopy | 655 |
| 6 | Medical University of Vienna | HAM10000 / vienna_dias | Vienna, Austria | dermoscopy | 351 |
| 7 | DermaCon-IN | DermaCon-IN | India | **clinical photography** | 61 |

Also given: eight disease classes, two of them rare by a rule fixed in advance
(Dermatofibroma 1.03%, Vascular lesion 1.09%); a frozen DenseNet-121 feature extractor;
nine aggregation rules behind one interface; four attacks; 408 pre-registered runs across
three seeds; a Solidity ledger measured on-chain over 2,400 real rounds; 45 unit tests; a
public website; and a live seven-hospital console that trains in about a second a round.

And the headline finding, which is a good one: **at coverage 1 — one hospital holding a
disease — a rare-class claim cannot be verified through any channel available to a
federated server.** Four channels tested, four closed.

---

## 3. What is expected, and where the project falls short

### 3.1 Expected: that an Indian project is about Indian patients

**Given:** of the 18,658 cases in the live federation, 18,597 are European or
unattributed. Five of the seven hospitals sit in two cities, Barcelona and Vienna; one is
unidentified. The Indian centre contributes **61 images — 0.33% of the federation.**

**The problem:** "Six real hospitals" is true and is doing a lot of work in the write-up.
It should read "six real centres, five of them in two European cities". An examiner who
notices that the project never says where the hospitals are will assume it was avoided.
It was not avoided — until this week nobody had looked it up — but that is not a defence
anyone will accept twice.

### 3.2 Expected: that the model works on Indian skin — and that you can check

This is the serious one.

**Measured, from DermaCon-IN's own metadata (n = 5,444 of 5,450 with a value recorded):**

| Fitzpatrick type | images | share |
| --- | --- | --- |
| FST I–II | **0** | **0%** |
| FST III | 1,403 | 25.8% |
| FST IV | 2,620 | 48.1% |
| FST V | 1,285 | 23.6% |
| FST VI | 136 | 2.5% |

So **74.2% of Indian patients in this dataset are Fitzpatrick IV–VI**, and not one is
I–II.

**And now the part that should go straight into the limitations section:** the HAM10000
metadata file shipped with FLamby has these columns and no others —
`lesion_id, image_id, dx, dx_type, age, sex, localization, dataset`. **There is no
skin-tone field.** The training data for four of the six centres cannot be stratified by
skin tone *at all*, because the information was never recorded. You therefore cannot
measure whether this model is worse on Indian skin, let alone fix it. That is not a flaw
in this project's method; it is a flaw in the benchmark the field has standardised on, and
saying so with the column list as evidence is a stronger contribution than another
accuracy number.

**What is not claimed here:** we have not measured the model's accuracy by skin tone,
because 61 images across five Fitzpatrick/Monk bands cannot support it. Do not report
per-skin-tone accuracy on that n. Report the gap instead.

### 3.3 Expected: that the disease list matches Indian clinical practice

**Measured, DermaCon-IN by main class:**

| class | share |
| --- | --- |
| Infectious Disorders | 40.9% |
| Inflammatory Disorders | 29.2% |
| Pigmentary Disorders | 15.2% |
| Skin Appendages Disorders | 8.8% |
| Other | 2.9% |
| Keratinisation Disorders | 1.3% |
| **Neoplasms and tumours** | **1.0%** |

The eight ISIC classes are a **skin-cancer** taxonomy. Seventy per cent of an Indian
dermatology dataset is infection and inflammation, and tumours are one per cent.

Consequently, of 5,450 Indian photographs, **61 carry a diagnosis that maps into the ISIC
taxonomy without a clinical judgement call — about one in ninety.** The mapping and the
exclusions are in `server/hospitals.py` and shown in the console, with reasons. Several
exclusions are traps worth knowing about: *Actinic Dermatitis* (31 images with the two
variants) is a photodermatitis and **not** actinic keratosis; five separate "nevus"
diagnoses — epidermal, depigmentosus, anaemicus, Becker, sebaceous — are **not**
melanocytic naevi.

**The honest reading:** this project is not about the problem Indian dermatology clinics
have. It is about rare skin cancer, which matters, and which in India is seen in tertiary
oncology centres rather than in the outpatient departments DermaCon-IN draws from. Say
that, rather than implying the Indian dataset validates the work.

### 3.4 Expected: that the imaging matches what Indian clinics have

Every one of the six main centres sends **dermoscopy**. The Indian centre sends **clinical
photography** — an ordinary camera. The whole pipeline, including the colour-constancy
preprocessing, assumes a dermatoscope.

Dermatoscopes are not standard equipment in Indian district hospitals or primary care. If
the deployment story is "this could run in Indian hospitals", the honest version is "this
could run in Indian hospitals that already have dermatoscopes and a teledermatology
pathway", which is a much smaller and more specific claim — and a defensible one.

### 3.5 Expected: that a federated study uses real sites

DermaCon-IN **does not record which hospital took each photograph.** The project's Indian
"hospitals" are six age bands (split D1) plus a near-IID control (D0). This is disclosed
everywhere, which is to the project's credit, but an examiner will still say: *age bands
are not hospitals, so nothing you measured on D1 is a federated result about India.* That
objection is correct and the project should concede it rather than argue.

### 3.6 Expected: that negative results are framed, not just reported

The project reports its failures honestly — too honestly, in one specific sense. Read
cold, the results section is a list of things that did not work: G0a failed, G1 failed,
DG2 not cleared, G0c not passed, Tier B underpowered, the F1-concealment split reversed.

They are not a list of failures. They are the four closed channels of a boundary result,
and they should be presented in that shape from the first page, not assembled at the end.
The design note already makes this argument; the paper has not caught up with it.

---

## 4. What is to be done

Ordered by value for effort. Nothing here needs new data or a GPU except the last item.

**1. Fix the framing of the hospitals. (One hour, no compute.)**
Put the hospitals table into the paper and the website. Say "five of the six centres are in
Barcelona and Vienna; the sixth is unidentified" in the limitations. State that the
client-to-source mapping was established by counting HAM10000's metadata, not assumed.

**2. Add a skin-tone limitation backed by the column list. (One hour.)**
State plainly: HAM10000's metadata records no skin tone, so no skin-tone audit of the
training data is possible; DermaCon-IN records it and is 74.2% Fitzpatrick IV–VI; the two
cannot be compared. This is a contribution, not an apology — frame it as a finding about
the benchmark.

**3. Rewrite the Indian-dataset section around taxonomy coverage. (Two hours.)**
The current section says "we tested on a second dataset". The stronger claim is: *we
measured how much of an Indian dermatology dataset the standard Western skin-cancer
taxonomy can even express, and the answer is about 1 in 90.* Put the exclusion table in,
traps and all. It is the most original thing the Indian data gave the project.

**4. Add the modality caveat wherever deployment is mentioned. (Thirty minutes.)**
Dermoscopy in, dermoscopy out. Narrow the deployment claim to settings that have
dermatoscopes.

**5. Concede the constructed-split objection in one sentence. (Ten minutes.)**
"DermaCon-IN has no site information, so our D1 split is constructed from age bands and no
result on it is a federated claim about Indian hospitals."

**6. Name real Indian candidates for future work. (One hour of reading.)**
Future work should name what a real Indian federation would need — multi-site ethics
approval, a shared labelling protocol, and at minimum skin-tone recording at enrolment —
rather than saying "future work will extend to Indian hospitals".

**7. Run the attestation experiment. (Two to three hours of CPU.)**
Already pre-registered in `docs/DESIGN_NOTE_attestation.md`, with its pass/fail bar and a
written-down prediction that it will fail against a consistent liar. It is the project's
own proposed answer and it is the one obvious gap in the results.

**8. Re-run Tier B with enough power. (About six GPU hours.)**
Recall rather than F1, three seeds, a longer post-turn window. The current confirmation
could not resolve an effect smaller than its own noise and says so.

---

## 5. What should not be done

- **Do not report per-skin-tone accuracy on 61 images.** Five bands, single digits in
  some of them. It would be the kind of over-claim the rest of the project avoids.
- **Do not map the remaining DermaCon-IN diagnoses into ISIC classes to make the Indian
  contribution look bigger.** Dermatosis Papulosa Nigra (17 images) is arguably a
  seborrhoeic keratosis variant, and pyogenic granuloma is arguably in ISIC's vascular
  class — "arguably" is exactly why they are excluded and flagged.
- **Do not retro-fit the aim to the findings.** The one-word shift in the design note
  ("EARN makes rare-class aggregation safe" to "coverage determines whether it can be") is
  defensible because the gates stand as recorded. A second re-framing would not be.
- **Do not claim MSK is Memorial Sloan Kettering.** FLamby says "Anonymous".

---

## 6. The grade, bluntly

As a piece of research engineering and research conduct: strong. The pre-registration log
is the best thing in the repository and it is the thing most student projects do not have
at all.

As a piece of work about Indian healthcare: it is not one yet, and the quickest way to
make the submission honest is to stop implying that it is. The project has measured
something genuinely interesting about Indian data — that the standard taxonomy cannot
express 99% of it, and that the benchmark it is built on cannot be audited for skin tone.
Those two sentences are worth more than a seventh hospital with 61 images, and they are
already true and already evidenced.
