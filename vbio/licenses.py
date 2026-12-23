"""Upstream license classification and explicit `--accept-license` gating for vBio."""
from __future__ import annotations

from typing import Any, Sequence

from vbio.types import LicenseAcceptanceRequiredError, LicenseInfo

# Checked FIRST (fail-closed): any match requires explicit `--accept-license`.
_RESTRICTED_MARKERS: tuple[tuple[str, bool | None], ...] = (
    ("non-commercial", False),
    ("noncommercial", False),
    ("academic only", False),
    ("academic non-commercial", False),
    ("alphafold 3 terms", False),
    ("source-available", False),
    ("sal 1.0", False),
    ("hosting-restricted", False),
    ("cambrian open license", None),
    ("biohub esm model terms", None),
    ("acceptable use", None),
    ("aup", None),
    ("nvidia open model", None),
    ("opendde", None),
    ("community license", None),
    ("terms of use", None),
    ("proprietary", False),
)

# Checked ONLY when no restricted marker matched.
_PERMISSIVE_MARKERS: tuple[tuple[str, str], ...] = (
    ("apache-2.0", "Apache-2.0"),
    ("apache 2.0", "Apache-2.0"),
    ("apache license 2.0", "Apache-2.0"),
    ("apache license, version 2.0", "Apache-2.0"),
    ("bsd-3-clause", "BSD-3-Clause"),
    ("bsd 3-clause", "BSD-3-Clause"),
    ("bsd-2-clause", "BSD-2-Clause"),
    ("bsd 2-clause", "BSD-2-Clause"),
    ("cc by 4.0", "CC-BY-4.0"),
    ("cc-by-4.0", "CC-BY-4.0"),
    ("creative commons attribution 4.0", "CC-BY-4.0"),
    ("mit", "MIT"),
    ("isc", "ISC"),
    ("unlicense", "Unlicense"),
    ("beer-ware", "Beerware"),
)


def classify_license(
    license_note: str,
    license_url: str = "",
    *,
    requires_acceptance: bool | None = None,
) -> LicenseInfo:
    """Classify an upstream license string into permissive vs gated (`requires_acceptance`).

    Policy is fail-closed:
      - Any restricted, non-commercial, source-available, or custom-terms marker
        sets ``requires_acceptance=True`` (even if paired with a permissive string
        such as ``"Cambrian Open License / MIT"``).
      - Unrecognized or empty license strings also default to ``requires_acceptance=True``.
      - An explicit ``requires_acceptance`` boolean from an arm overrides heuristics.
    """
    note = (license_note or "").strip()
    url = (license_url or "").strip()
    lower = note.lower()

    if not note:
        req = True if requires_acceptance is None else bool(requires_acceptance)
        return LicenseInfo(
            name="Unspecified upstream license",
            url=url,
            spdx="",
            requires_acceptance=req,
            commercial_ok=None,
            notice="Upstream license metadata missing; explicit acceptance required.",
        )

    for marker, commercial_ok in _RESTRICTED_MARKERS:
        if marker in lower:
            req = True if requires_acceptance is None else bool(requires_acceptance)
            return LicenseInfo(
                name=note,
                url=url,
                spdx="",
                requires_acceptance=req,
                commercial_ok=commercial_ok,
                notice="Governed by upstream non-commercial, source-available, or custom model terms.",
            )

    for marker, spdx in _PERMISSIVE_MARKERS:
        if marker in lower:
            req = False if requires_acceptance is None else bool(requires_acceptance)
            return LicenseInfo(
                name=note,
                url=url,
                spdx=spdx,
                requires_acceptance=req,
                commercial_ok=True,
                notice="Permissive upstream license.",
            )

    req = True if requires_acceptance is None else bool(requires_acceptance)
    return LicenseInfo(
        name=note,
        url=url,
        spdx="",
        requires_acceptance=req,
        commercial_ok=None,
        notice="Custom or unrecognized upstream license; review terms and pass --accept-license.",
    )


def annotate_weight_row(row: dict[str, Any], *, arm: str) -> dict[str, Any]:
    """Return a copy of a weight status dict enriched with `arm` and `license_info`."""
    out = dict(row)
    out.setdefault("arm", arm)
    explicit_req = out.get("requires_license_acceptance")
    if explicit_req is None and isinstance(out.get("license_info"), dict):
        explicit_req = out["license_info"].get("requires_acceptance")
    info = classify_license(
        str(out.get("license", "")),
        str(out.get("license_url", "")),
        requires_acceptance=bool(explicit_req) if explicit_req is not None else None,
    )
    out["license_info"] = info.to_dict()
    out["requires_license_acceptance"] = info.requires_acceptance
    return out


def check_license_gate(
    artifacts: Sequence[dict[str, Any]],
    *,
    accept_license: bool = False,
    context: str = "install model weights",
) -> list[dict[str, Any]]:
    """Enforce explicit `--accept-license` gating for any restricted/custom-terms artifacts.

    Returns the list of gated artifacts (empty when all artifacts are permissive).
    Raises `LicenseAcceptanceRequiredError` when gated artifacts exist and `accept_license=False`.
    """
    gated: list[dict[str, Any]] = []
    for item in artifacts:
        explicit = item.get("requires_license_acceptance")
        info = classify_license(
            str(item.get("license", "")),
            str(item.get("license_url", "")),
            requires_acceptance=bool(explicit) if explicit is not None else None,
        )
        if info.requires_acceptance:
            gated.append(
                {
                    "id": str(item.get("id", item.get("engine", "unknown"))),
                    "arm": str(item.get("arm", "")),
                    "license": info.name,
                    "license_url": info.url,
                    "notice": info.notice,
                }
            )

    if gated and not accept_license:
        lines = [
            f"Explicit upstream license acceptance is required to {context}:",
        ]
        for g in gated:
            url_part = f" ({g['license_url']})" if g["license_url"] else ""
            arm_part = f"[{g['arm']}] " if g["arm"] else ""
            lines.append(f"  - {arm_part}{g['id']}: {g['license']}{url_part}")
        lines.append(
            "Review the upstream license terms above and re-run with `--accept-license` "
            "(or `accept_license=True` in Python)."
        )
        raise LicenseAcceptanceRequiredError("\n".join(lines), artifacts=gated)

    return gated
