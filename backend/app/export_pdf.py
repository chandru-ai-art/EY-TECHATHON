"""Conversation export helper (plain text + Unicode-aware PDF)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from fpdf import FPDF

# Primary Latin Unicode font candidates (regular, bold)
_PRIMARY_FONT_CANDIDATES: list[tuple[str, str | None]] = [
    (
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
]

# Indic script fallback fonts (family_id, regular_path, bold_path)
_INDIC_FALLBACK_FONTS: list[tuple[str, list[str], list[str]]] = [
    (
        "NamiDevanagari",
        [
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        ],
        ["/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"],
    ),
    (
        "NamiTamil",
        ["/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"],
        ["/usr/share/fonts/truetype/noto/NotoSansTamil-Bold.ttf"],
    ),
    (
        "NamiTelugu",
        ["/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf"],
        ["/usr/share/fonts/truetype/noto/NotoSansTelugu-Bold.ttf"],
    ),
    (
        "NamiKannada",
        ["/usr/share/fonts/truetype/noto/NotoSansKannada-Regular.ttf"],
        ["/usr/share/fonts/truetype/noto/NotoSansKannada-Bold.ttf"],
    ),
    (
        "NamiBengali",
        ["/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"],
        ["/usr/share/fonts/truetype/noto/NotoSansBengali-Bold.ttf"],
    ),
    (
        "NamiGujarati",
        ["/usr/share/fonts/truetype/noto/NotoSansGujarati-Regular.ttf"],
        ["/usr/share/fonts/truetype/noto/NotoSansGujarati-Bold.ttf"],
    ),
    (
        "NamiGurmukhi",
        ["/usr/share/fonts/truetype/noto/NotoSansGurmukhi-Regular.ttf"],
        ["/usr/share/fonts/truetype/noto/NotoSansGurmukhi-Bold.ttf"],
    ),
]


def format_conversation_text(
    title: str, messages: list[dict[str, Any]]
) -> str:
    lines = [
        "============================================================",
        "NAMI – AI-Powered Citizen Service Navigator",
        f"Conversation: {title}",
        f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "============================================================",
        "",
    ]
    for msg in messages:
        role = "Citizen (आप)" if msg.get("role") == "user" else "NAMI"
        content = (msg.get("content") or "").strip()
        lines.append(f"[{role}]")
        lines.append(content)
        sources = msg.get("sources") or []
        if sources:
            src_names = ", ".join(
                s.get("document_name", "")
                + (f" (p.{s['page']})" if s.get("page") else (f" – {s['section']}" if s.get("section") else ""))
                for s in sources
            )
            lines.append(f"Sources: {src_names}")
        lines.append("")
    return "\n".join(lines)


def _first_existing(paths: list[str]) -> str | None:
    for p in paths:
        if Path(p).exists():
            return p
    return None


def _pick_unicode_font() -> str | None:
    for regular, _bold in _PRIMARY_FONT_CANDIDATES:
        if Path(regular).exists():
            return regular
    return None


def _register_multilingual_fonts(pdf: FPDF) -> tuple[bool, bool]:
    """Register Latin primary font + all available Indic fallback fonts.

    Returns (unicode_ok, has_bold).
    """
    primary_regular: str | None = None
    primary_bold: str | None = None
    for reg, bold in _PRIMARY_FONT_CANDIDATES:
        if Path(reg).exists():
            primary_regular = reg
            primary_bold = bold if (bold and Path(bold).exists()) else None
            break

    if not primary_regular:
        return False, False

    pdf.add_font("NamiUnicode", "", primary_regular)
    has_bold = False
    if primary_bold:
        pdf.add_font("NamiUnicode", "B", primary_bold)
        has_bold = True

    fallback_ids: list[str] = []
    for family_id, reg_paths, bold_paths in _INDIC_FALLBACK_FONTS:
        reg_file = _first_existing(reg_paths)
        if not reg_file:
            continue
        pdf.add_font(family_id, "", reg_file)
        bold_file = _first_existing(bold_paths)
        if bold_file:
            pdf.add_font(family_id, "B", bold_file)
        fallback_ids.append(family_id)

    if fallback_ids:
        pdf.set_fallback_fonts(fallback_ids, exact_match=False)

    return True, has_bold


def _latin1_safe(text: str) -> str:
    return text.encode("latin-1", "replace").decode("latin-1")


def build_conversation_pdf(
    title: str, messages: list[dict[str, Any]]
) -> bytes:
    """Build a clean, readable PDF of the citizen's conversation across all 9 languages."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    unicode_ok, has_bold = _register_multilingual_fonts(pdf)
    base_family = "NamiUnicode" if unicode_ok else "Helvetica"
    bold_style = "B" if (has_bold or not unicode_ok) else ""

    def set_text_font(size: float, bold: bool = False, italic: bool = False) -> None:
        if unicode_ok:
            pdf.set_font(base_family, bold_style if bold else "", size=size)
        else:
            style = "B" if bold else ("I" if italic else "")
            pdf.set_font(base_family, style, size=size)

    def write_text(w: float, h: float, text: str) -> None:
        safe = text if unicode_ok else _latin1_safe(text)
        pdf.multi_cell(w, h, safe, new_x="LMARGIN", new_y="NEXT")

    set_text_font(18, bold=True)
    pdf.set_text_color(18, 38, 58)
    write_text(0, 10, "NAMI – Citizen Service Navigator")
    set_text_font(10)
    pdf.set_text_color(68, 91, 115)
    write_text(0, 6, f"{title}  |  {datetime.now().strftime('%d %b %Y, %H:%M')}")
    pdf.ln(4)
    pdf.set_draw_color(213, 226, 236)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    for msg in messages:
        is_user = msg.get("role") == "user"
        pdf.set_text_color(27, 108, 168) if is_user else pdf.set_text_color(30, 125, 90)
        set_text_font(10, bold=True)
        write_text(0, 6, "Citizen Question:" if is_user else "NAMI Answer:")

        pdf.set_text_color(18, 38, 58)
        set_text_font(11)
        write_text(0, 6.5, (msg.get("content") or "").strip())

        sources = msg.get("sources") or []
        if sources:
            pdf.set_text_color(68, 91, 115)
            set_text_font(9, italic=True)
            src_str = "Official source: " + ", ".join(
                s.get("document_name", "") for s in sources
            )
            write_text(0, 5.5, src_str)
        pdf.ln(4)

    return bytes(pdf.output())


def _has_uharfbuzz() -> bool:
    try:
        import uharfbuzz  # noqa: F401

        return True
    except Exception:
        return False


def build_case_file_pdf(case_file: dict[str, Any]) -> bytes:
    """Generate a structured Service-Readiness Case File PDF strictly from a validated CaseFile dict."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    unicode_ok, has_bold = _register_multilingual_fonts(pdf)
    base_family = "NamiUnicode" if unicode_ok else "Helvetica"
    bold_style = "B" if (has_bold or not unicode_ok) else ""

    def set_text_font(size: float, bold: bool = False) -> None:
        if unicode_ok:
            pdf.set_font(base_family, bold_style if bold else "", size=size)
        else:
            pdf.set_font(base_family, "B" if bold else "", size=size)

    def write_line(w: float, h: float, text: str) -> None:
        safe = text if unicode_ok else _latin1_safe(text)
        pdf.multi_cell(w, h, safe, new_x="LMARGIN", new_y="NEXT")

    # Header & Mock Banner
    set_text_font(16, bold=True)
    pdf.set_text_color(18, 38, 58)
    write_line(0, 9, "NAMI – Mock Service-Readiness Case File")

    mock_app = case_file.get("mock_application") or {}
    set_text_font(10, bold=True)
    pdf.set_text_color(154, 91, 19)
    write_line(0, 6, mock_app.get("mock_banner") or "MOCK / DRAFT — NOT OFFICIAL")

    disclaimer = case_file.get("authority_disclaimer") or (
        "THIS IS A MOCK SERVICE-READINESS REPORT. IT IS NOT AN OFFICIAL ELIGIBILITY DECISION, "
        "APPLICATION APPROVAL OR GOVERNMENT APPLICATION SUBMISSION."
    )
    set_text_font(9, bold=True)
    pdf.set_text_color(140, 45, 25)
    write_line(0, 5.5, disclaimer)
    pdf.ln(2)

    # Case metadata
    set_text_font(9.5)
    pdf.set_text_color(68, 91, 115)
    write_line(
        0,
        5.5,
        f"Case ID: {case_file.get('case_file_id')} | Status: {case_file.get('case_status')} | "
        f"Language: {case_file.get('report_language')} | Generated: {case_file.get('generated_at')}",
    )
    pdf.set_draw_color(213, 226, 236)
    pdf.line(10, pdf.get_y() + 1, 200, pdf.get_y() + 1)
    pdf.ln(5)

    # 1. Service Pathway & Citizen Request
    req = case_file.get("citizen_request") or {}
    set_text_font(11.5, bold=True)
    pdf.set_text_color(27, 108, 168)
    write_line(0, 6.5, "1. Citizen Request & Service Pathway")
    set_text_font(10)
    pdf.set_text_color(18, 38, 58)
    write_line(0, 5.5, f"Pathway: {req.get('selected_service_pathway') or 'Unavailable'}")
    if req.get("original_request"):
        write_line(0, 5.5, f"Request: {req.get('original_request')}")
    pdf.ln(3)

    # 2. Collected Information
    coll = case_file.get("collected_information") or {}
    set_text_font(11.5, bold=True)
    pdf.set_text_color(27, 108, 168)
    write_line(0, 6.5, "2. Collected Information")
    set_text_font(10)
    pdf.set_text_color(18, 38, 58)
    write_line(0, 5.5, f"Confirmed: {coll.get('confirmed_facts') or {}}")
    write_line(0, 5.5, f"Unconfirmed (awaiting confirmation): {coll.get('unconfirmed_facts') or {}}")
    write_line(0, 5.5, f"Missing facts: {', '.join(coll.get('missing_facts') or []) or 'None'}")
    pdf.ln(3)

    # 3. Deterministic Requirement Statuses
    set_text_font(11.5, bold=True)
    pdf.set_text_color(27, 108, 168)
    write_line(0, 6.5, "3. Requirement Evaluation Statuses")
    set_text_font(9.5)
    pdf.set_text_color(18, 38, 58)
    reqs = case_file.get("requirements") or []
    if not reqs:
        write_line(0, 5.5, "No approved service requirements loaded.")
    else:
        for r in reqs:
            refs = ", ".join(r.get("source_references") or [])
            write_line(
                0,
                5.5,
                f"- {r.get('requirement_id')}: [{r.get('requirement_status')}] {r.get('explanation')} (Source: {refs})",
            )
    pdf.ln(3)

    # 4. Document Checklist Table
    set_text_font(11.5, bold=True)
    pdf.set_text_color(27, 108, 168)
    write_line(0, 6.5, "4. Personalized Document Checklist")
    set_text_font(9.5)
    pdf.set_text_color(18, 38, 58)
    items = (case_file.get("document_checklist") or {}).get("all_items") or []
    if not items:
        write_line(0, 5.5, "No approved document requirements available.")
    else:
        for item in items:
            write_line(
                0,
                5.5,
                f"- {item.get('document_type')} | Requirement: {item.get('requirement_status')} | "
                f"Evidence: {item.get('evidence_status')} | Source: {item.get('source_document_id')} v{item.get('source_version')} -> {item.get('next_action')}",
            )
    pdf.ln(3)

    # 5. Recommendations & Approved Referral Info
    recs = case_file.get("recommendations") or {}
    set_text_font(11.5, bold=True)
    pdf.set_text_color(27, 108, 168)
    write_line(0, 6.5, "5. Next Action & Approved Referral Information")
    set_text_font(10)
    pdf.set_text_color(18, 38, 58)
    write_line(0, 5.5, f"Recommended next action: {recs.get('recommended_next_action') or ''}")
    refs_list = recs.get("approved_referral_information") or []
    if refs_list:
        for ref in refs_list:
            write_line(
                0,
                5.5,
                f"Approved referral channel: {ref.get('approved_channel')} ({ref.get('description')}) [Source: {ref.get('source_document_id')}]",
            )
    else:
        write_line(0, 5.5, mock_app.get("referral_disclosure") or "No approved referral contact information available.")
    pdf.ln(4)

    # Font / Indic shaping disclosure
    set_text_font(8.5)
    pdf.set_text_color(100, 116, 139)
    if not _has_uharfbuzz():
        write_line(
            0,
            4.5,
            "Note: Indic Unicode fonts are embedded; complex conjunct ligature shaping requires uharfbuzz (not installed in this runtime).",
        )

    return bytes(pdf.output())
