"""The paper's comparison tables, with a last column this project can actually fill in.

Table III of the paper quotes an average embedding rate for every compared scheme and
Table IV quotes a feature matrix. Neither is re-run here - the other schemes are not part
of this project - so their cells stay labelled as published values. What this module adds
is the row and column this implementation owns: the measured average rate beside the
published ones, and each Table IV property restated with the experiment that backs it.
"""

from __future__ import annotations

from .batch import IDEAL_NPCR, summarise

# Paper Table III, average embedding rate over the ten test images, in bpp.
# Quoted values; none of these schemes is reimplemented here.
SCHEME_RATES = (
    ("Wu et al. [29]", 1.8403),
    ("Chen et al. [30]", 0.5000),
    ("Chen et al. [31]", 3.5000),
    ("Hua et al. [32]", 2.3372),
    ("Hua et al. [32], full size", 4.3072),
    ("Yu et al. [33]", 2.7383),
    ("Chen & Xu [34]", 3.3319),
    ("Qin et al. [35]", 1.0807),
    ("Hua et al. [36]", 1.7401),
    ("PSS-DRDHEI (paper)", 5.2288),
)

# Paper Table IV, one property per row: how the compared schemes handle it, in the
# paper's own words (Section IV-F), and what this implementation does instead.
FEATURE_MATRIX = (
    {
        "property": "Sharing domain",
        "published": "Shamir's polynomial over GF(p), so share values stop at 250 and overflow pixels need preprocessing plus a location map.",
        "ours": "Shamir over GF(2^8), so a share byte is a full byte and no location map exists anywhere in the header.",
        "evidence": "E3, E15, E21",
        "measured": "share_domain",
    },
    {
        "property": "Relation inside a pair or block",
        "published": "Pixel pairs and blocks stay correlated after encryption, which the paper calls a security weakness.",
        "ours": "The image is shrunk before sharing and expanded after, so adjacent share pixels carry unrelated stream bytes.",
        "evidence": "E3, E21",
        "measured": "mean_abs_correlation",
    },
    {
        "property": "Randomness of the shares",
        "published": "Confirmed by entropy and differential analysis on the paper's own shares.",
        "ours": "Measured on the shares this implementation produced, against the ideal values of Eqs. 20 and 21.",
        "evidence": "E3, E21",
        "measured": "share_randomness",
    },
    {
        "property": "Average embedding rate",
        "published": "The paper reports 5.2288 bpp and is the only scheme above 5 bpp.",
        "ours": "Every bundled image run once through the complete pipeline and averaged.",
        "evidence": "E21",
        "measured": "mean_bpp",
    },
    {
        "property": "Original recovered exactly",
        "published": "Total for every scheme except Chen et al. [30].",
        "ours": "Array equality against the original at Stage 3, image by image.",
        "evidence": "E1, E15, E19, E21",
        "measured": "stage3_exact",
    },
    {
        "property": "Progressive recovery",
        "published": "Available in the proposed scheme and in none of the compared ones.",
        "ours": "Stage 1 from any r shares, Stage 2 and Stage 3 from the same subset, each verified exactly.",
        "evidence": "E1, E15, E21",
        "measured": "stages_exact",
    },
    {
        "property": "Recovery after a damaged share (beyond Table IV)",
        "published": "Not a property the paper's table covers.",
        "ours": "Shares are verified before use, an invalid one is dropped, and Stage 3 still returns the original byte for byte.",
        "evidence": "E13, E20, E21",
        "measured": "resilient",
    },
)


def _cell(kind: str, summary: dict) -> str:
    """Fill one Table IV cell from the batch summary, so the claim is a measurement."""
    if kind == "share_domain":
        return (
            f"share bytes span {summary['share_min_value']} to {summary['share_max_value']}, so no value "
            f"has to be reserved for overflow"
        )
    if kind == "mean_abs_correlation":
        return f"mean absolute adjacent correlation {summary['mean_abs_correlation']:.4f} over both directions"
    if kind == "share_randomness":
        return (
            f"entropy {summary['mean_share_entropy']:.4f} bits, NPCR {summary['mean_npcr']:.4f} % "
            f"against the {IDEAL_NPCR:.4f} % ideal"
        )
    if kind == "mean_bpp":
        return f"{summary['mean_bpp_paper']:.4f} bpp over {summary['images']} images"
    if kind == "stage3_exact":
        return f"{summary['stage3_exact']} of {summary['images']} images exact at Stage 3"
    if kind == "stages_exact":
        return "all three stages exact" if summary["all_exact"] else "not every stage exact"
    if kind == "resilient":
        return (
            f"{summary['tampered_shares_detected']} of {summary['images']} damaged shares detected, "
            f"{summary['resilient_recoveries']} exact recoveries"
        )
    raise ValueError(f"unknown measured cell {kind!r}")


def comparison(rows: list[dict]) -> dict:
    """Return the paper's comparison tables with this implementation's column filled in."""
    summary = summarise(rows)
    rates = [
        {"scheme": name, "bpp": bpp, "source": "paper Table III", "ours": False} for name, bpp in SCHEME_RATES
    ]
    rates.append(
        {
            "scheme": "This implementation",
            "bpp": summary["mean_bpp_paper"],
            "source": f"E21, {summary['images']} images measured",
            "ours": True,
        }
    )
    published_mean = SCHEME_RATES[-1][1]
    best_competitor = max(bpp for _, bpp in SCHEME_RATES[:-1])
    gap = round(summary["mean_bpp_paper"] - published_mean, 4)
    features = [
        {
            "property": row["property"],
            "published": row["published"],
            "ours": row["ours"],
            "evidence": row["evidence"],
            "measured": _cell(row["measured"], summary),
        }
        for row in FEATURE_MATRIX
    ]
    return {
        "rates": rates,
        "features": features,
        "paper_average_bpp": published_mean,
        "measured_average_bpp": summary["mean_bpp_paper"],
        "average_gap_bpp": gap,
        "best_competitor_bpp": round(best_competitor, 4),
        "verdict": (
            f"The paper's Table III averages {published_mean:.4f} bpp for the proposed scheme and "
            f"{best_competitor:.4f} bpp for its strongest competitor. This implementation measured "
            f"{summary['mean_bpp_paper']:.4f} bpp averaged over {summary['images']} images, "
            f"{abs(gap):.4f} bpp {'above' if gap >= 0 else 'below'} the published average. The other "
            f"schemes' rates are quoted, not re-run; only the last row here is ours."
        ),
    }
