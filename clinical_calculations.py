"""
Clinical calculation utilities shared across the dataset generator,
training pipeline, and report generator.

Implements:
  - Pure Tone Average (PTA)
  - ASHA degree-of-hearing-loss classification
  - AMA/AAO-HNS (1979) hearing disability percentage formula
"""

PTA_FREQS_IDX = [1, 2, 3, 4]  # indices into FREQS = [250,500,1000,2000,4000,8000] -> 500,1000,2000,4000


def pure_tone_average(thresholds_by_freq):
    """thresholds_by_freq: dict {250:.., 500:.., 1000:.., 2000:.., 4000:.., 8000:..}"""
    vals = [thresholds_by_freq[f] for f in [500, 1000, 2000, 4000]]
    return sum(vals) / len(vals)


def degree_of_hearing_loss(pta):
    """ASHA standard degree classification from PTA (dB HL)."""
    if pta <= 15:
        return "Normal"
    elif pta <= 25:
        return "Slight"
    elif pta <= 40:
        return "Mild"
    elif pta <= 55:
        return "Moderate"
    elif pta <= 70:
        return "Moderately Severe"
    elif pta <= 90:
        return "Severe"
    else:
        return "Profound"


def monaural_hearing_impairment(pta):
    """
    AMA (1979) monaural hearing impairment formula:
    1.5% impairment for every dB the PTA exceeds 25 dB HL, capped at 100%.
    PTA below 25 dB = 0% impairment. PTA at/above 91.67 dB = 100%.
    """
    impairment = 1.5 * (pta - 25)
    return max(0.0, min(100.0, impairment))


def binaural_hearing_impairment(pta_better_ear, pta_worse_ear):
    """
    AAO/AMA (1979) binaural formula, weights the better ear 5x more than the worse ear:
    Binaural % = [(5 * better_ear_%) + worse_ear_%] / 6
    """
    better_pct = monaural_hearing_impairment(pta_better_ear)
    worse_pct = monaural_hearing_impairment(pta_worse_ear)
    if better_pct <= worse_pct:
        b, w = better_pct, worse_pct
    else:
        b, w = worse_pct, better_pct  # ensure "better" really is the lower-impairment ear
    return ((5 * b) + w) / 6


def classify_type(ac_thresholds, bc_thresholds, freqs=(250, 500, 1000, 2000, 4000, 8000),
                   normal_cutoff=25, gap_cutoff=10):
    """
    Rule-based type classification (used as ground truth / sanity check,
    independent of what the CNN predicts from the image).
    ac_thresholds, bc_thresholds: lists aligned with freqs.
    """
    ac_avg = sum(ac_thresholds) / len(ac_thresholds)
    bc_avg = sum(bc_thresholds) / len(bc_thresholds)
    gap = ac_avg - bc_avg

    ac_normal = ac_avg <= normal_cutoff
    bc_normal = bc_avg <= normal_cutoff
    significant_gap = gap >= gap_cutoff

    if ac_normal and bc_normal:
        return "normal"
    if bc_normal and not ac_normal and significant_gap:
        return "conductive"
    if not bc_normal and not significant_gap:
        return "sensorineural"
    if not bc_normal and significant_gap:
        return "mixed"
    return "sensorineural"  # fallback


def full_report_values(freqs, ac_r, bc_r, ac_l, bc_l):
    """
    Given per-frequency thresholds for both ears, compute everything needed
    for the clinical report: PTA, degree, type, monaural %, binaural %.
    """
    freq_map_r_ac = dict(zip(freqs, ac_r))
    freq_map_l_ac = dict(zip(freqs, ac_l))

    pta_r = pure_tone_average(freq_map_r_ac)
    pta_l = pure_tone_average(freq_map_l_ac)

    degree_r = degree_of_hearing_loss(pta_r)
    degree_l = degree_of_hearing_loss(pta_l)

    type_r = classify_type(ac_r, bc_r, freqs)
    type_l = classify_type(ac_l, bc_l, freqs)

    mono_r = monaural_hearing_impairment(pta_r)
    mono_l = monaural_hearing_impairment(pta_l)
    binaural = binaural_hearing_impairment(pta_l, pta_r)  # order doesn't matter, function sorts internally

    return {
        "right_ear": {"pta": round(pta_r, 1), "degree": degree_r, "type": type_r,
                      "monaural_impairment_pct": round(mono_r, 1)},
        "left_ear": {"pta": round(pta_l, 1), "degree": degree_l, "type": type_l,
                     "monaural_impairment_pct": round(mono_l, 1)},
        "binaural_impairment_pct": round(binaural, 1),
    }