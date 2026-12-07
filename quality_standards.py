"""
GauSamriddhi - Quality Standards and Recommendation Rules

This module keeps quality-reference rules separate from the ML models.

Important:
- Regulatory/specification rules are only applied when the applicable
  product category is known.
- FDN and FDA are NOT treated as universal regulatory pass/fail limits.
- Missing CP/FDN measurements result in REVIEW; otherwise V1 gives nutritional guidance rather than regulatory pass/fail.
"""

# ============================================================
# SOURCE REFERENCES
# ============================================================

BIS_FEED_STANDARD = "BIS IS 2052:2023 - Compounded Feeds for Cattle"

SILAGE_SOURCE = (
    "Government of India - Department of Animal Husbandry "
    "and Dairying - Feeding of Silage"
)


# ============================================================
# FEED SAFETY LIMITS
# ============================================================

# IS 2052:2023:
# Aflatoxin B1 maximum:
# - 20 ppb for plant-based raw material/product
# - 50 ppb in the specified solvent-extracted rice bran case
#
# For our V1, we use the general product limit of 20 ppb unless
# a more specific product category is explicitly provided.

FEED_AFLATOXIN_B1_LIMIT_PPB = 20.0

# IS 2052:2023 maximum cadmium in product.

FEED_CADMIUM_LIMIT_PPM = 0.5


# ============================================================
# SILAGE QUALITY REFERENCES
# ============================================================

# Government of India DAHD:
# Good-quality silage pH = 4.0 to 4.2

SILAGE_PH_MIN = 4.0
SILAGE_PH_MAX = 4.2


# ============================================================
# GENERAL RECOMMENDATION STATUS
# ============================================================

STATUS_GOOD = "good"
STATUS_ATTENTION = "attention"
STATUS_SAFETY_ALERT = "safety_alert"
STATUS_REVIEW = "review"


# ============================================================
# HELPER
# ============================================================

def _to_float(value):
    """Safely convert a value to float."""
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ============================================================
# FEED ASSESSMENT
# ============================================================

def assess_feed_quality(
    protein=None,
    fdn=None,
    fda=None,
    aflatoxin_b1=None,
    cadmium=None,
    feed_type=None,
):
    """Assess feed safety and give a farmer-facing nutritional recommendation.

    When no specific compounded-feed type is selected, the V1 recommendation
    uses a five-level CP + FDN nutritional-balance screen. These bands are
    screening guidance, not universal BIS pass/fail limits.

    If a specific BIS compounded-feed type is selected, the applicable BIS
    protein minimum is still checked. Safety alerts always take priority.
    """

    protein = _to_float(protein)
    fdn = _to_float(fdn)
    fda = _to_float(fda)
    aflatoxin_b1 = _to_float(aflatoxin_b1)
    cadmium = _to_float(cadmium)

    reasons = []
    alerts = []

    # --------------------------------------------------------
    # 1. Safety checks -- always take priority
    # --------------------------------------------------------

    if aflatoxin_b1 is not None and aflatoxin_b1 > FEED_AFLATOXIN_B1_LIMIT_PPB:
        alerts.append(
            f"Aflatoxin B1 is above the {FEED_AFLATOXIN_B1_LIMIT_PPB:.0f} ppb "
            "reference limit."
        )

    if cadmium is not None and cadmium > FEED_CADMIUM_LIMIT_PPM:
        alerts.append(
            f"Cadmium is above the {FEED_CADMIUM_LIMIT_PPM:.1f} ppm "
            "reference limit."
        )

    if alerts:
        return {
            "status": STATUS_SAFETY_ALERT,
            "label": "Safety Alert",
            "recommendation": (
                "Do not use this batch for routine feeding until the safety issue "
                "is addressed and the feed is verified."
            ),
            "reasons": alerts,
            "source": BIS_FEED_STANDARD,
            "parameters": {
                "Protein": protein,
                "FDN": fdn,
                "FDA": fda,
                "Aflatoxin_B1": aflatoxin_b1,
                "Cadmium": cadmium,
            },
        }

    # --------------------------------------------------------
    # 2. Product-specific BIS protein check
    # --------------------------------------------------------

    protein_limit = None
    if feed_type == "type_1":
        protein_limit = 22.0
    elif feed_type == "type_2":
        protein_limit = 20.0

    if protein_limit is not None and protein is not None:
        if protein < protein_limit:
            reasons.append(
                f"Protein is below the applicable BIS minimum of {protein_limit:.0f}%."
            )
        else:
            reasons.append(
                f"Protein meets the applicable BIS minimum of {protein_limit:.0f}%."
            )

        if protein < protein_limit:
            return {
                "status": STATUS_ATTENTION,
                "label": "Attention",
                "recommendation": (
                    "Protein is below the selected BIS compounded-feed specification. "
                    "Recheck the formulation and balance the ration before feeding."
                ),
                "reasons": reasons,
                "source": BIS_FEED_STANDARD,
                "parameters": {
                    "Protein": protein, "FDN": fdn, "FDA": fda,
                    "Aflatoxin_B1": aflatoxin_b1, "Cadmium": cadmium,
                },
            }

    # --------------------------------------------------------
    # 3. Five-level nutritional balance screen
    # --------------------------------------------------------

    if protein is None or fdn is None:
        return {
            "status": STATUS_REVIEW,
            "label": "Review",
            "recommendation": (
                "Protein and fibre measurements are needed to give the farmer "
                "a nutritional balance recommendation."
            ),
            "reasons": ["Protein or FDN value is missing."],
            "source": "ICAR/NDDB nutritional guidance; BIS where applicable",
            "parameters": {
                "Protein": protein, "FDN": fdn, "FDA": fda,
                "Aflatoxin_B1": aflatoxin_b1, "Cadmium": cadmium,
            },
        }

    # Screening bands are deliberately described as nutritional guidance,
    # not regulatory limits. They are aligned with Indian forage/feed examples
    # published by ICAR, including CP around 7-18% and NDF around 55-72%.
    protein_score = 2 if protein >= 12 else 1 if protein >= 8 else 0
    fibre_score = 2 if fdn <= 60 else 1 if fdn <= 70 else 0
    balance_score = protein_score + fibre_score

    if balance_score == 4:
        label = "Excellent Nutritional Balance"
        status = STATUS_GOOD
        recommendation = (
            "Protein and fibre show a strong nutritional balance. The feed can be "
            "used as part of a properly balanced ration matched to the animal's needs."
        )
    elif balance_score == 3:
        label = "Good Nutritional Balance"
        status = STATUS_GOOD
        recommendation = (
            "The feed has a good protein–fibre balance. Use it as part of a balanced "
            "ration and adjust other ingredients according to milk yield and animal needs."
        )
    elif balance_score == 2:
        label = "Moderate — Balance the Ration"
        status = STATUS_ATTENTION
        recommendation = (
            "The nutritional balance is moderate. Consider balancing the ration with "
            "an appropriate protein or energy source rather than relying on this feed alone."
        )
    elif balance_score == 1:
        label = "Attention — High Fibre / Low Protein"
        status = STATUS_ATTENTION
        recommendation = (
            "The protein–fibre balance needs attention. Supplement with a suitable "
            "protein/energy source and avoid using this feed as the sole component of the ration."
        )
    else:
        label = "Poor Nutritional Balance"
        status = STATUS_ATTENTION
        recommendation = (
            "The sample shows low protein together with high fibre. Rebalance the "
            "ration with suitable higher-protein and energy feeds before routine feeding."
        )

    reasons.append(f"Crude protein: {protein:.1f}% — used as a nutritional indicator.")
    reasons.append(f"FDN: {fdn:.1f}% — higher FDN generally means more fibre and can limit intake.")

    if fda is not None:
        reasons.append(f"FDA: {fda:.1f}% — recorded as a digestibility-related fibre indicator.")

    return {
        "status": status,
        "label": label,
        "recommendation": recommendation,
        "reasons": reasons,
        "source": (
            "ICAR/NDDB nutritional guidance; BIS IS 2052:2023 where applicable"
        ),
        "parameters": {
            "Protein": protein,
            "FDN": fdn,
            "FDA": fda,
            "Aflatoxin_B1": aflatoxin_b1,
            "Cadmium": cadmium,
        },
    }


# ============================================================
# SILAGE ASSESSMENT
# ============================================================

def assess_silage_quality(
    ph=None,
    protein=None,
    fdn=None,
    fda=None,
    aflatoxin_b1=None,
    mold_detected=False,
):
    """
    Assess silage quality.

    The primary documented V1 quality reference here is silage pH.
    Mold detection is treated as a safety/quality alert.

    Protein, FDN and FDA remain recorded nutritional measurements
    and are not assigned arbitrary universal pass/fail limits.
    """

    ph = _to_float(ph)
    protein = _to_float(protein)
    fdn = _to_float(fdn)
    fda = _to_float(fda)
    aflatoxin_b1 = _to_float(aflatoxin_b1)

    reasons = []
    alerts = []

    # --------------------------------------------------------
    # 1. Mold
    # --------------------------------------------------------

    if mold_detected:
        alerts.append(
            "Mold was detected in the silage sample."
        )

    # --------------------------------------------------------
    # 2. Aflatoxin
    # --------------------------------------------------------

    if aflatoxin_b1 is not None:
        if aflatoxin_b1 > FEED_AFLATOXIN_B1_LIMIT_PPB:
            alerts.append(
                f"Aflatoxin B1 is above the {FEED_AFLATOXIN_B1_LIMIT_PPB:.0f} ppb "
                "reference limit."
            )

    if alerts:
        return {
            "status": STATUS_SAFETY_ALERT,
            "label": "Safety Alert",
            "recommendation": (
                "Do not feed this silage based on this screening result. "
                "Further verification is recommended."
            ),
            "reasons": alerts,
            "source": SILAGE_SOURCE,
            "parameters": {
                "pH": ph,
                "Protein": protein,
                "FDN": fdn,
                "FDA": fda,
                "Aflatoxin_B1": aflatoxin_b1,
                "Mold": bool(mold_detected),
            },
        }

    # --------------------------------------------------------
    # 3. pH
    # --------------------------------------------------------

    if ph is None:
        reasons.append(
            "pH was not provided, so silage fermentation quality "
            "cannot be assessed using the pH reference."
        )

        return {
            "status": STATUS_REVIEW,
            "label": "Review",
            "recommendation": (
                "Silage pH was not available. "
                "Review the sample before feeding."
            ),
            "reasons": reasons,
            "source": SILAGE_SOURCE,
            "parameters": {
                "pH": ph,
                "Protein": protein,
                "FDN": fdn,
                "FDA": fda,
                "Aflatoxin_B1": aflatoxin_b1,
                "Mold": bool(mold_detected),
            },
        }

    if SILAGE_PH_MIN <= ph <= SILAGE_PH_MAX:
        reasons.append(
            f"pH {ph:.1f} is within the {SILAGE_PH_MIN:.1f}–"
            f"{SILAGE_PH_MAX:.1f} reference range for good-quality silage."
        )

        pH_good = True

    else:
        reasons.append(
            f"pH {ph:.1f} is outside the {SILAGE_PH_MIN:.1f}–"
            f"{SILAGE_PH_MAX:.1f} reference range."
        )

        pH_good = False

    # --------------------------------------------------------
    # 4. Nutritional measurements
    # --------------------------------------------------------

    if protein is not None:
        reasons.append(
            "Protein recorded as a nutritional measurement."
        )

    if fdn is not None:
        reasons.append(
            "FDN recorded as a nutritional measurement."
        )

    if fda is not None:
        reasons.append(
            "FDA recorded as a nutritional measurement."
        )

    # --------------------------------------------------------
    # 5. Final silage recommendation
    # --------------------------------------------------------

    if pH_good:
        return {
            "status": STATUS_GOOD,
            "label": "Good Quality",
            "recommendation": (
                "No mold or checked toxin alert was detected and the "
                "measured pH is within the documented good-quality range."
            ),
            "reasons": reasons,
            "source": SILAGE_SOURCE,
            "parameters": {
                "pH": ph,
                "Protein": protein,
                "FDN": fdn,
                "FDA": fda,
                "Aflatoxin_B1": aflatoxin_b1,
                "Mold": bool(mold_detected),
            },
        }

    return {
        "status": STATUS_ATTENTION,
        "label": "Attention",
        "recommendation": (
            "The silage pH is outside the documented good-quality range. "
            "Review the silage before feeding."
        ),
        "reasons": reasons,
        "source": SILAGE_SOURCE,
        "parameters": {
            "pH": ph,
            "Protein": protein,
            "FDN": fdn,
            "FDA": fda,
            "Aflatoxin_B1": aflatoxin_b1,
            "Mold": bool(mold_detected),
        },
    }