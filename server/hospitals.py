"""
Who the hospitals actually are.

The console used to call them "Hospital 1" to "Hospital 6", which is accurate and useless:
the first question anyone asks is *which* hospitals. This module answers that, and is careful
about the difference between what a source states and what we worked out.

How the mapping was established
-------------------------------
FLamby's README lists the six centres as BCN, HAM_vidir_molemax, HAM_vidir_modern,
HAM_rosendahl, MSK, HAM_vienna_dias, and separately lists per-centre image counts. It never
says "centre i is name i", so the obvious reading is positional and would be a guess.

It is not a guess, because the counts settle it. HAM10000's own metadata file, counted
directly (`HAM10000_metadata`, the `dataset` column), gives vidir_molemax 3,954,
vidir_modern 3,363, rosendahl 2,259, vienna_dias 439 - total 10,015. FLamby's client totals
are 12,413 / 3,954 / 3,363 / 2,259 / 819 / 439. Four of those match a HAM sub-source exactly
and uniquely, and 12,413 + 10,015 + 819 = 23,247, FLamby's total. So clients 1, 2, 3 and 5
are the four HAM sub-sources, and clients 0 and 4 are BCN and MSK, largest to smallest.

What is NOT established, and is therefore not claimed below
-----------------------------------------------------------
* **MSK is not identified.** FLamby's README says "MSK Dataset: (c) Anonymous". Memorial
  Sloan Kettering staff co-organised ISIC 2019, which is where the informal reading comes
  from, but no source we could reach states that the MSK images came from that hospital.
  So this file says "not stated" and the UI shows it that way.
* **The four HAM sub-sources are not explained.** FLamby credits HAM10000 as a whole to the
  ViDIR Group at the Medical University of Vienna. It does not say what distinguishes
  molemax from modern from rosendahl from vienna_dias. The FLamby paper says only that the
  split is "based on the imaging acquisition system used: as one hospital used 3 different
  imaging technologies throughout time, we end up with a 6-client federated version". No
  device is named anywhere, so no device is named here.
* **BCN20000 has 19,424 images** (its own paper) against client 0's 12,413. No source we
  read explains the difference, so both numbers are recorded and neither is reconciled.

Every field below carries a `provenance`: "stated" (a source says it), "counted" (we counted
it ourselves from data in this repository), or "not stated" (nobody says, and we do not
guess).
"""

from __future__ import annotations

# ---------------------------------------------------------------- the six real centres

STATED, COUNTED, UNKNOWN = "stated", "counted", "not stated"

PROFILES: dict[int, dict] = {
    1: {
        "centre": 0,
        "code": "BCN",
        "institution": "Hospital Clínic de Barcelona",
        "department": "Department of Dermatology",
        "city": "Barcelona",
        "country": "Spain",
        "source_dataset": "BCN_20000",
        "modality": "dermoscopy",
        "images_in_source": 19424,
        "provenance": {
            "institution": STATED,
            "city": STATED,
            "country": STATED,
            "mapping": COUNTED,
        },
        "note": (
            "The largest centre by a wide margin: it holds 53% of all training images, and "
            "the 50% row cap exists because of it. BCN_20000 itself has 19,424 images; "
            "12,413 of them are in Fed-ISIC2019 and no source we read explains the gap."
        ),
    },
    2: {
        "centre": 1,
        "code": "HAM_vidir_molemax",
        "institution": "Medical University of Vienna",
        "department": "ViDIR Group, Department of Dermatology",
        "city": "Vienna",
        "country": "Austria",
        "source_dataset": "HAM10000",
        "modality": "dermoscopy",
        "images_in_source": 3954,
        "provenance": {
            "institution": STATED,
            "city": STATED,
            "country": STATED,
            "mapping": COUNTED,
            "sub_source": UNKNOWN,
        },
        "note": (
            "Almost entirely one disease: 2,977 of its 3,163 training images are melanocytic "
            "naevi. A hospital with a great deal of data and almost no variety."
        ),
    },
    3: {
        "centre": 2,
        "code": "HAM_vidir_modern",
        "institution": "Medical University of Vienna",
        "department": "ViDIR Group, Department of Dermatology",
        "city": "Vienna",
        "country": "Austria",
        "source_dataset": "HAM10000",
        "modality": "dermoscopy",
        "images_in_source": 3363,
        "provenance": {
            "institution": STATED,
            "city": STATED,
            "country": STATED,
            "mapping": COUNTED,
            "sub_source": UNKNOWN,
        },
        "note": (
            "The rare-disease specialist of the real split. It holds 1.5x its share of "
            "Dermatofibroma and 2.2x its share of Vascular lesion, and is the centre the "
            "constructed S2 split concentrates the rare cases into."
        ),
    },
    4: {
        "centre": 3,
        "code": "HAM_rosendahl",
        "institution": "Medical University of Vienna",
        "department": "ViDIR Group, Department of Dermatology",
        "city": "Vienna",
        "country": "Austria",
        "source_dataset": "HAM10000",
        "modality": "dermoscopy",
        "images_in_source": 2259,
        "provenance": {
            "institution": STATED,
            "city": STATED,
            "country": STATED,
            "mapping": COUNTED,
            "sub_source": UNKNOWN,
        },
        "note": (
            "Holds exactly 20 Dermatofibroma cases - the holder threshold is 20, so this "
            "centre sits precisely on the line the study drew in advance."
        ),
    },
    5: {
        "centre": 4,
        "code": "MSK",
        "institution": None,
        "department": None,
        "city": None,
        "country": None,
        "source_dataset": "MSK",
        "modality": "dermoscopy",
        "images_in_source": 819,
        "provenance": {
            "institution": UNKNOWN,
            "city": UNKNOWN,
            "country": UNKNOWN,
            "mapping": COUNTED,
        },
        "note": (
            "FLamby credits this one to \"Anonymous\". It holds no Dermatofibroma and no "
            "Vascular lesion at all, which makes it the centre the A1 attack impersonates: "
            "a hospital that has never seen either rare disease claiming to be the expert."
        ),
    },
    6: {
        "centre": 5,
        "code": "HAM_vienna_dias",
        "institution": "Medical University of Vienna",
        "department": "ViDIR Group, Department of Dermatology",
        "city": "Vienna",
        "country": "Austria",
        "source_dataset": "HAM10000",
        "modality": "dermoscopy",
        "images_in_source": 439,
        "provenance": {
            "institution": STATED,
            "city": STATED,
            "country": STATED,
            "mapping": COUNTED,
            "sub_source": UNKNOWN,
        },
        "note": (
            "The smallest centre: 351 training images, 1.9% of the federation. Under plain "
            "averaging its voice is almost inaudible whatever it holds."
        ),
    },
}

# ---------------------------------------------------------------- the Indian centre

INDIA_ID = 7
INDIA_PROFILE = {
    "centre": None,
    "code": "DERMACON-IN",
    "institution": "DermaCon-IN (multi-centre, India)",
    "department": None,
    "city": None,
    "country": "India",
    "source_dataset": "DermaCon-IN",
    "modality": "clinical photography",
    "images_in_source": 5450,
    "provenance": {
        "institution": STATED,
        "country": STATED,
        "city": UNKNOWN,
        "mapping": COUNTED,
    },
    "note": (
        "Not part of Fed-ISIC2019. 5,450 clinical photographs from India, of which only 61 "
        "carry a diagnosis that maps to the eight ISIC classes without a judgement call. "
        "Different imaging modality - an ordinary camera, not a dermatoscope - so it is a "
        "genuine domain shift, and it is labelled as one everywhere it appears."
    ),
}

#: DermaCon-IN `Disease_label` -> Fed-ISIC2019 class index. Only diagnoses that are the same
#: disease under a different name. Anything needing a clinical judgement is excluded below.
DERMACON_TO_ISIC: dict[str, int] = {
    "Melanoma": 0,
    "Nevocytic nevus": 1,
    "Basal Cell Carcinoma": 2,
    "Seborrheic Keratosis": 4,
    "Dermatofibroma": 5,
    "Hemangioma": 6,
    "Cherry Angioma": 6,
    "Squamous Cell Carcinoma": 7,
}

#: Deliberately NOT mapped, with the reason. Several of these are traps: a name that looks
#: like an ISIC class and is a different disease. Kept here so the decision is reviewable.
DERMACON_EXCLUDED: dict[str, str] = {
    "Actinic Dermatitis": "a photodermatitis, not actinic keratosis - the names rhyme, the diseases do not",
    "Chronic actinic dermatitis": "same trap as above; 31 images between the two",
    "Epidermal nevus": "not a melanocytic naevus; keratinocytic",
    "Nevus Depigmentosis": "a pigmentary defect, not a melanocytic naevus",
    "Nevus anemicus": "a vascular anomaly of tone, not a melanocytic naevus",
    "Becker nevus": "a hamartoma, not a melanocytic naevus",
    "Nevus sebaceous": "an adnexal hamartoma, not a melanocytic naevus",
    "Inflammatory Linear Verrucous Epidermal Nevus": "an inflammatory naevoid condition",
    "Keratosis pilaris": "a follicular keratinisation disorder, not a benign keratosis lesion",
    "Dermatosis Papulosa Nigra": (
        "arguably a seborrhoeic keratosis variant in darker skin, so arguably ISIC's benign "
        "keratosis class - but that is a clinical judgement, and it is 17 images, so it is "
        "excluded and flagged rather than quietly folded in"
    ),
    "Granuloma pyogenic": (
        "ISIC 2019's vascular-lesion class is often read as including pyogenic granuloma; "
        "excluded here because we could not confirm that definition from a primary source"
    ),
    "Keratoacanthoma": "often grouped with squamous cell carcinoma; same reason, not confirmed",
    "Bowen's Metastasis": "a metastasis, not Bowen's disease",
    "Cutaneous amyloidosis": "no ISIC class",
    "Trichoepithelioma": "no ISIC class",
    "Lipoma": "no ISIC class",
    "Neurofibroma": "no ISIC class",
}


def profile(hospital_id: int) -> dict | None:
    if hospital_id == INDIA_ID:
        return INDIA_PROFILE
    return PROFILES.get(hospital_id)


def display_name(hospital_id: int, fallback: str) -> str:
    p = profile(hospital_id)
    if not p:
        return fallback
    return p["institution"] or f"{p['code']} (institution not stated)"
