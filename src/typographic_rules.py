"""Typographic measurement rule engine.

Implements the Word Height Measurement Sequence Matrix (SEQ 1-7, NUMERIC,
ANNOTATIONS) and the six-step priority rule engine that determines which
characters govern a token's bounding-box height.

The public surface is small and stable:

    classify_char(ch)              -> SequenceGroup
    evaluate_token_rule(token_str) -> TokenRule
    recalculate_typographic_box(y0, total_height_px, rule, dpi) -> TypographicBox

All coordinate arithmetic uses the caller's pixel space; DPI conversion
happens inside ``TypographicBox`` only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

# ---------------------------------------------------------------------------
# Output DPI mandated by the specification
# ---------------------------------------------------------------------------
TYPOGRAPHIC_DPI: float = 800.0
POINTS_PER_INCH: float = 72.0

# ---------------------------------------------------------------------------
# 1.  SEQUENCE TAXONOMY
# ---------------------------------------------------------------------------

class SequenceGroup(str, Enum):
    """Priority groups for typographic height governance."""
    SEQ_1    = "SEQ_1"     # Uppercase A-Z except Q  (priority 1)
    SEQ_2    = "SEQ_2"     # Uppercase Q             (priority 1, tail governs)
    SEQ_3    = "SEQ_3"     # Short lowercase          (priority 4 / least)
    SEQ_4    = "SEQ_4"     # Lowercase ascenders      (priority 2)
    SEQ_5    = "SEQ_5"     # Lowercase descenders     (priority 3)
    NUMERIC  = "NUMERIC"   # Digits 0-9 and decimal numerals
    SEQ_7    = "SEQ_7"     # Greek alphabet (excluded / no height contribution)
    SUPER    = "SUPER"     # Superscript characters / tokens
    SUB      = "SUB"       # Subscript characters / tokens
    OTHER    = "OTHER"     # Punctuation, spaces, unclassified


# Members per group (characters only; for token-level detection see _has_*)
_SEQ_1_CHARS: frozenset[str] = frozenset(
    "ABCDEFGHIJKLMNOPRSTUVWXYZ"   # 25 uppercase, Q excluded
)
_SEQ_2_CHARS: frozenset[str] = frozenset("Q")
_SEQ_4_CHARS: frozenset[str] = frozenset("bdfhiklt")    # lowercase ascenders
_SEQ_5_CHARS: frozenset[str] = frozenset("gjpqy")       # lowercase descenders
_SEQ_3_CHARS: frozenset[str] = frozenset("acemnorsuvwxz")  # short lowercase

# Unicode superscript and subscript codepoints
_SUPERSCRIPT_CHARS: frozenset[str] = frozenset(
    "⁰¹²³⁴⁵⁶⁷⁸⁹ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"
    "⁺⁻⁼⁽⁾ⁿ"
)
_SUBSCRIPT_CHARS: frozenset[str] = frozenset(
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₔₕₖₗₘₙₚₛₜ"
)

# Greek block: U+0370–U+03FF  plus  U+1F00–U+1FFF (extended Greek)
_GREEK_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")

def classify_char(ch: str) -> SequenceGroup:
    """Return the ``SequenceGroup`` for a single Unicode character.

    Parameters
    ----------
    ch:
        A single character string.

    Returns
    -------
    SequenceGroup
        The group that governs this character's typographic contribution.
    """
    if len(ch) != 1:
        raise ValueError(f"classify_char expects a single character, got {ch!r}")

    if ch in _SUPERSCRIPT_CHARS:
        return SequenceGroup.SUPER
    if ch in _SUBSCRIPT_CHARS:
        return SequenceGroup.SUB
    if _GREEK_RE.match(ch):
        return SequenceGroup.SEQ_7
    if ch in _SEQ_1_CHARS:
        return SequenceGroup.SEQ_1
    if ch in _SEQ_2_CHARS:
        return SequenceGroup.SEQ_2
    if ch in _SEQ_4_CHARS:
        return SequenceGroup.SEQ_4
    if ch in _SEQ_5_CHARS:
        return SequenceGroup.SEQ_5
    if ch in _SEQ_3_CHARS:
        return SequenceGroup.SEQ_3
    if ch.isdigit() or ch == ".":
        return SequenceGroup.NUMERIC
    return SequenceGroup.OTHER


# ---------------------------------------------------------------------------
# 2.  TOKEN RULE ENGINE
# ---------------------------------------------------------------------------

class RuleStep(str, Enum):
    """Which step of the six-step decision matrix governs a token."""
    STEP_1          = "step_1_capital"           # Initial SEQ_1 capital
    STEP_2          = "step_2_Q"                 # Initial Q
    STEP_3          = "step_3_x_height"          # All SEQ_3 (x-height only)
    STEP_4          = "step_4_ascender"          # Initial ascender
    STEP_5          = "step_5_descender"         # Initial descender
    STEP_6          = "step_6_mixed"             # SEQ_3 start, higher-priority inside
    NUMERIC         = "numeric"                  # Digits / decimal
    SUPERSCRIPT     = "superscript"              # Elevated exponent / footnote
    SUBSCRIPT       = "subscript"                # Low stoichiometric subscript
    EXCLUDED        = "excluded"                 # SEQ_7 Greek — no measurement
    UNCLASSIFIED    = "unclassified"             # Punctuation / other


@dataclass(frozen=True)
class TokenRule:
    """Result of ``evaluate_token_rule`` for a single token string.

    Attributes
    ----------
    step:
        Which rule step governs the token.
    governing_char:
        The specific character that triggered the rule (the first governing
        character in the token), or ``None`` when the entire token is uniform
        (e.g. all SEQ_3 or pure Greek).
    governing_group:
        The ``SequenceGroup`` of ``governing_char``.
    has_descender:
        True when the token contains at least one SEQ_5 descender.  The
        bounding-box logic uses this to apply the descender-tail exclusion.
    annotation_base:
        For SUPERSCRIPT / SUBSCRIPT tokens: the base text before the
        annotation characters; ``None`` otherwise.
    annotation_part:
        For SUPERSCRIPT / SUBSCRIPT tokens: the annotation characters;
        ``None`` otherwise.
    """
    step: RuleStep
    governing_char: str | None
    governing_group: SequenceGroup
    has_descender: bool
    annotation_base: str | None = None
    annotation_part: str | None = None


def evaluate_token_rule(token_str: str) -> TokenRule:
    """Determine the governing typographic rule for *token_str*.

    Implements Steps 1–6, NUMERIC, SUPERSCRIPT, SUBSCRIPT, EXCLUDED, and
    UNCLASSIFIED per the specification.

    Parameters
    ----------
    token_str:
        A single rendered word or run of characters (no leading/trailing
        whitespace required; the function strips it internally).

    Returns
    -------
    TokenRule
        The rule that should govern the vertical bounding box for this token.
    """
    token = token_str.strip()
    if not token:
        return TokenRule(
            step=RuleStep.UNCLASSIFIED,
            governing_char=None,
            governing_group=SequenceGroup.OTHER,
            has_descender=False,
        )

    # Treat a trailing run of modifier characters as an annotation, while
    # filtering modifier and excluded glyphs from primary rule selection.
    annotation_start = len(token)
    while annotation_start and classify_char(token[annotation_start - 1]) in (
        SequenceGroup.SUPER,
        SequenceGroup.SUB,
    ):
        annotation_start -= 1
    annotation = token[annotation_start:]
    base = token[:annotation_start]
    annotation_group = (
        classify_char(annotation[0]) if annotation else SequenceGroup.OTHER
    )
    annotation_step = (
        RuleStep.SUPERSCRIPT
        if annotation_group == SequenceGroup.SUPER
        else RuleStep.SUBSCRIPT
    )

    eligible = [
        (character, classify_char(character))
        for character in base or token
        if classify_char(character)
        not in (
            SequenceGroup.SEQ_7,
            SequenceGroup.SUPER,
            SequenceGroup.SUB,
            SequenceGroup.OTHER,
        )
    ]
    if not eligible:
        return TokenRule(
            step=RuleStep.EXCLUDED
            if any(classify_char(character) == SequenceGroup.SEQ_7 for character in token)
            else RuleStep.UNCLASSIFIED,
            governing_char=None,
            governing_group=SequenceGroup.SEQ_7
            if any(classify_char(character) == SequenceGroup.SEQ_7 for character in token)
            else SequenceGroup.OTHER,
            has_descender=False,
            annotation_base=base if annotation else None,
            annotation_part=annotation or None,
        )

    first_char, first_group = eligible[0]
    has_descender = any(group == SequenceGroup.SEQ_5 for _, group in eligible)
    if first_group == SequenceGroup.SEQ_1:
        step = RuleStep.STEP_1
    elif first_group == SequenceGroup.SEQ_2:
        step = RuleStep.STEP_2
    elif first_group == SequenceGroup.NUMERIC:
        step = RuleStep.NUMERIC
    elif first_group == SequenceGroup.SEQ_4:
        step = RuleStep.STEP_4
    elif first_group == SequenceGroup.SEQ_5:
        step = RuleStep.STEP_5
    elif first_group == SequenceGroup.SEQ_3:
        higher_priority = {
            SequenceGroup.SEQ_1,
            SequenceGroup.SEQ_2,
            SequenceGroup.SEQ_4,
            SequenceGroup.SEQ_5,
        }
        governing = next(
            (
                (character, group)
                for character, group in eligible[1:]
                if group in higher_priority
            ),
            None,
        )
        if governing is None:
            step = RuleStep.STEP_3
        else:
            first_char, first_group = governing
            step = RuleStep.STEP_6
    else:
        step = RuleStep.UNCLASSIFIED

    return TokenRule(
        step=annotation_step if annotation else step,
        governing_char=first_char,
        governing_group=first_group,
        has_descender=has_descender,
        annotation_base=base if annotation else None,
        annotation_part=annotation or None,
    )


# ---------------------------------------------------------------------------
# 3.  BOUNDING-BOX RECALCULATION
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TypographicBox:
    """Recalculated vertical bounding box for one token or text line.

    Coordinate convention: ``box_top`` and ``box_bottom`` are pixel offsets
    measured from the **top** of the image (y increases downward).

    Attributes
    ----------
    box_top:
        Y coordinate of the cap-height line (= ``y0`` for cap/ascender rules,
        slightly lower for x-height-only rules).
    box_bottom:
        Y coordinate of the baseline (descenders excluded).
    rule:
        The ``TokenRule`` that produced this box.
    height_px:
        ``box_bottom - box_top``  (always ≥ 0).
    height_pt:
        ``height_px * 72.0 / 800.0``  (points at 800 DPI).
    height_mm:
        ``height_px * 25.4 / 800.0``  (millimetres at 800 DPI).
    dpi:
        Always ``800.0`` for the typographic output.
    superscript_box:
        Isolated box for the superscript portion (``None`` if not applicable).
    """
    box_top: float
    box_bottom: float
    rule: TokenRule
    height_px: float
    height_pt: float
    height_mm: float
    dpi: float
    superscript_box: "TypographicBox | None" = None
    subscript_base_box: "TypographicBox | None" = None


def recalculate_typographic_box(
    y0: float,
    total_height_px: float,
    rule: TokenRule,
    dpi: float = TYPOGRAPHIC_DPI,
    *,
    baseline_y: float | None = None,
    x_height_ratio: float = 0.52,
    cap_height_ratio: float = 1.0,
    superscript_baseline_ratio: float = 0.30,
    superscript_height_ratio: float = 0.60,
) -> TypographicBox:
    """Compute a ``TypographicBox`` from raw pixel geometry and a ``TokenRule``.

    Parameters
    ----------
    y0:
        Top pixel of the OCR / detection bounding box (image-top-relative).
    total_height_px:
        Full pixel height of that bounding box.
    rule:
        The ``TokenRule`` returned by ``evaluate_token_rule``.
    dpi:
        Output DPI for unit conversion.  Defaults to 800 as specified.
    x_height_ratio:
        Fraction of the cap-height span ``(baseline_y - y0)`` that represents
        the x-height zone above the baseline.  Default 0.52 (typical Latin
        sans-serif).  Applied against the cap-height span, NOT against the full
        bounding-box height, so descender space below the baseline does not
        shrink the computed x-height.
    cap_height_ratio:
        Fraction of ``total_height_px`` occupied by cap-height above the
        baseline.  Default 1.0 (the full raw box when no descenders are
        present in the governing character).
    superscript_baseline_ratio:
        How far above the primary baseline the superscript baseline sits,
        as a fraction of ``total_height_px``.  Default 0.30.
    superscript_height_ratio:
        Size of the superscript box relative to the primary box height.
        Default 0.60.

    Returns
    -------
    TypographicBox
    """
    if total_height_px <= 0:
        raise ValueError("total_height_px must be positive")

    # A pixel-derived baseline can be supplied by the OCR measurement path.
    # The ratio remains a fallback when no usable image geometry is available.
    if baseline_y is None:
        baseline_y = (
            y0 + total_height_px
            if rule.step == RuleStep.STEP_2
            else y0 + 0.72 * total_height_px
        )
    if not y0 <= baseline_y <= y0 + total_height_px:
        raise ValueError("baseline_y must fall within the detected text bounds")

    # cap_span is the distance from the top of the box to the baseline.
    # For x-height rules we apply x_height_ratio against this span, not against
    # total_height_px, so that descender space below the baseline is excluded
    # from the proportion.  This fixes the bug where tall OCR boxes (containing
    # descender room) caused the x-height top to be placed far too low.
    cap_span = max(1.0, baseline_y - y0)

    step = rule.step

    # -- Determine box_top --------------------------------------------------
    if step in (RuleStep.STEP_1, RuleStep.STEP_2, RuleStep.NUMERIC,
                RuleStep.STEP_4):
        # Governed by cap-height: top locks to y0
        box_top = y0

    elif step == RuleStep.STEP_6 and rule.governing_group in (
        SequenceGroup.SEQ_1,
        SequenceGroup.SEQ_2,
        SequenceGroup.SEQ_4,
        SequenceGroup.NUMERIC,
    ):
        box_top = y0

    elif step in (RuleStep.STEP_5, RuleStep.STEP_6):
        # Governed by a descender as the initial character — the visible top of
        # the descender glyph sits at x-height above the baseline.
        # Apply ratio against cap_span so descender space is not counted.
        box_top = baseline_y - x_height_ratio * cap_span

    elif step == RuleStep.STEP_3:
        # Entirely short lowercase: box top is x-height above baseline.
        # Apply ratio against cap_span so descender space is not counted.
        box_top = baseline_y - x_height_ratio * cap_span

    elif step == RuleStep.SUPERSCRIPT:
        # Superscript: build an isolated mini-box pinned to an elevated baseline.
        # The superscript occupies the upper portion of the bbox; we keep the
        # primary box anchored to the base-text geometry so the superscript does
        # not inflate the reported height of the base word.
        elevated_baseline = y0 + (1.0 - superscript_baseline_ratio) * total_height_px
        sup_height = superscript_height_ratio * total_height_px
        sup_top = elevated_baseline - sup_height
        sup_bottom = elevated_baseline
        sup_px = max(0.0, sup_bottom - sup_top)
        sup_pt = (sup_px * POINTS_PER_INCH) / dpi
        sup_mm = (sup_px * 25.4) / dpi
        sup_rule_copy = TokenRule(
            step=RuleStep.SUPERSCRIPT,
            governing_char=rule.governing_char,
            governing_group=rule.governing_group,
            has_descender=rule.has_descender,
            annotation_base=rule.annotation_base,
            annotation_part=rule.annotation_part,
        )
        # Primary box is based on the base text before the superscript
        # (do NOT pull the primary box top upward to accommodate the exponent)
        base_rule = evaluate_token_rule(rule.annotation_base or "")
        base_box = recalculate_typographic_box(
            y0,
            total_height_px,
            base_rule,
            dpi,
            baseline_y=baseline_y,
            x_height_ratio=x_height_ratio,
            cap_height_ratio=cap_height_ratio,
            superscript_baseline_ratio=superscript_baseline_ratio,
            superscript_height_ratio=superscript_height_ratio,
        )
        super_box = TypographicBox(
            box_top=sup_top,
            box_bottom=sup_bottom,
            rule=sup_rule_copy,
            height_px=sup_px,
            height_pt=round(sup_pt, 4),
            height_mm=round(sup_mm, 4),
            dpi=dpi,
        )
        return TypographicBox(
            box_top=base_box.box_top,
            box_bottom=base_box.box_bottom,
            rule=rule,
            height_px=base_box.height_px,
            height_pt=base_box.height_pt,
            height_mm=base_box.height_mm,
            dpi=dpi,
            superscript_box=super_box,
        )

    elif step == RuleStep.SUBSCRIPT:
        base_rule = evaluate_token_rule(rule.annotation_base or "")
        base_box = recalculate_typographic_box(
            y0,
            total_height_px,
            base_rule,
            dpi,
            baseline_y=baseline_y,
            x_height_ratio=x_height_ratio,
            cap_height_ratio=cap_height_ratio,
            superscript_baseline_ratio=superscript_baseline_ratio,
            superscript_height_ratio=superscript_height_ratio,
        )
        return TypographicBox(
            box_top=base_box.box_top,
            box_bottom=baseline_y,
            rule=rule,
            height_px=base_box.height_px,
            height_pt=base_box.height_pt,
            height_mm=base_box.height_mm,
            dpi=dpi,
        )

    else:
        # EXCLUDED, UNCLASSIFIED — return a zero-height sentinel
        return TypographicBox(
            box_top=y0,
            box_bottom=y0,
            rule=rule,
            height_px=0.0,
            height_pt=0.0,
            height_mm=0.0,
            dpi=dpi,
        )

    # -- Box bottom: always at baseline; descenders excluded ----------------
    box_bottom = baseline_y  # descender tails are below this — excluded

    # -- Final height -------------------------------------------------------
    height_px = max(0.0, box_bottom - box_top)
    height_pt = round((height_px * POINTS_PER_INCH) / dpi, 4)
    height_mm = round((height_px * 25.4) / dpi, 4)

    return TypographicBox(
        box_top=box_top,
        box_bottom=box_bottom,
        rule=rule,
        height_px=round(height_px, 4),
        height_pt=height_pt,
        height_mm=height_mm,
        dpi=dpi,
    )


# ---------------------------------------------------------------------------
# 4.  CONVENIENCE: apply rule engine + box recalculation in one call
# ---------------------------------------------------------------------------

def compute_typographic_height(
    token_str: str,
    y0: float,
    total_height_px: float,
    dpi: float = TYPOGRAPHIC_DPI,
    *,
    baseline_y: float | None = None,
    width_px: float | None = None,
    **box_kwargs,
) -> dict:
    """Full pipeline: classify token → evaluate rule → recalculate box → dict.

    Returns a plain ``dict`` that can be merged into an existing measurement
    record without breaking any existing keys.

    Keys added
    ----------
    ``typographic_rule``        : str  — rule step name
    ``governing_char``          : str | None
    ``governing_group``         : str  — SequenceGroup value
    ``has_descender``           : bool
    ``typographic_box_top``     : float — pixels
    ``typographic_box_bottom``  : float — pixels
    ``typographic_height_px``   : float
    ``typographic_height_pt``   : float — at 800 DPI
    ``typographic_height_mm``   : float — at 800 DPI
    ``typographic_dpi``         : float — always 800.0
    ``superscript_box``         : dict | None
    """
    rule = evaluate_token_rule(token_str)
    box = recalculate_typographic_box(
        y0, total_height_px, rule, dpi, baseline_y=baseline_y, **box_kwargs
    )

    measurement_width = (
        float(width_px)
        if width_px is not None and box.height_px > 0
        else 0.0 if width_px is not None else None
    )
    result: dict = {
        "typographic_rule":        rule.step.value,
        "governing_char":          rule.governing_char,
        "governing_group":         rule.governing_group.value,
        "has_descender":           rule.has_descender,
        "typographic_box_top":     round(box.box_top, 4),
        "typographic_box_bottom":  round(box.box_bottom, 4),
        "typographic_height_px":   box.height_px,
        "typographic_height_pt":   box.height_pt,
        "typographic_height_mm":   box.height_mm,
        "typographic_dpi":         box.dpi,
        "baseline_source": "image_geometry" if baseline_y is not None else "estimated",
        "measurement_width_px": (
            round(measurement_width, 4) if measurement_width is not None else None
        ),
        "measurement_width_pt": (
            round(measurement_width * POINTS_PER_INCH / dpi, 4)
            if measurement_width is not None
            else None
        ),
        "measurement_width_mm": (
            round(measurement_width * 25.4 / dpi, 4)
            if measurement_width is not None
            else None
        ),
        "superscript_box":         None,
        "subscript_base_box":      None,
    }

    if box.superscript_box is not None:
        sb = box.superscript_box
        result["superscript_box"] = {
            "box_top":    round(sb.box_top, 4),
            "box_bottom": round(sb.box_bottom, 4),
            "height_px":  sb.height_px,
            "height_pt":  sb.height_pt,
            "height_mm":  sb.height_mm,
        }

    return result
