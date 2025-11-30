# Exceptional Feature assisted by ChatGPT
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch

def summary_to_pdf(text: str) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.75*inch, rightMargin=0.75*inch,
        topMargin=1*inch, bottomMargin=1*inch
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="SectionHeading", parent=styles["Heading2"], spaceAfter=6))
    styles.add(ParagraphStyle(name="CustomBodyText", parent=styles["BodyText"], spaceAfter=4, leading=14))

    story = []
    # Title (only once)
    story.append(Paragraph("Comprehensive Diagnostic Report Summary", styles["TitleCenter"]))
    story.append(Spacer(1, 12))

    # Split on the first '---' and ignore everything before it (the two header lines)
    parts = text.split('---')
    if len(parts) > 1:
        sections = parts[1:]  # drop the title block
    else:
        sections = parts

    for sec in sections:
        lines = [l.strip() for l in sec.strip().split('\n') if l.strip()]
        if not lines:
            continue

        # First non-blank line is the section header
        header = lines[0].replace("#", "").replace("*", "").strip()
        story.append(Paragraph(header, styles["SectionHeading"]))

        bullets = []
        for line in lines[1:]:
            if line.startswith(("-", "●")):
                # normalize bullet markers
                bullets.append(line.lstrip("-● ").strip())
            else:
                story.append(Paragraph(line, styles["CustomBodyText"]))

        if bullets:
            items = [
                ListItem(Paragraph(b, styles["CustomBodyText"]), leftIndent=12)
                for b in bullets
            ]
            story.append(ListFlowable(items, bulletType='bullet', start='circle'))
            story.append(Spacer(1, 6))

    doc.build(story)
    pdf = buffer.getvalue()
    buffer.close()
    return pdf



######

# from io import BytesIO
# from reportlab.lib.pagesizes import letter
# from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
# from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
# from reportlab.lib.enums import TA_CENTER
# from reportlab.lib.units import inch
#
# def summary_to_pdf(text: str) -> bytes:
#     buffer = BytesIO()
#     doc = SimpleDocTemplate(
#         buffer, pagesize=letter,
#         leftMargin=0.75*inch, rightMargin=0.75*inch,
#         topMargin=1*inch, bottomMargin=1*inch
#     )
#
#     styles = getSampleStyleSheet()
#     styles.add(ParagraphStyle(
#         name="TitleCenter",
#         parent=styles["Title"],
#         alignment=TA_CENTER
#     ))
#     styles.add(ParagraphStyle(
#         name="SectionHeading",
#         parent=styles["Heading2"],
#         spaceAfter=6
#     ))
#     # Rename this to avoid collision
#     styles.add(ParagraphStyle(
#         name="CustomBodyText",
#         parent=styles["BodyText"],
#         spaceAfter=4,
#         leading=14
#     ))
#
#     story = []
#     story.append(Paragraph("Comprehensive Diagnostic Report Summary", styles["TitleCenter"]))
#     story.append(Spacer(1, 12))
#
#     sections = text.split('---')
#     for sec in sections:
#         lines = [l.strip() for l in sec.strip().split('\n') if l.strip()]
#         if not lines:
#             continue
#
#         header = lines[0].replace("###", "").replace("**", "").strip()
#         story.append(Paragraph(header, styles["SectionHeading"]))
#
#         bullets = []
#         for line in lines[1:]:
#             if line.startswith("-"):
#                 bullets.append(line.lstrip("- ").strip())
#             else:
#                 story.append(Paragraph(line, styles["CustomBodyText"]))
#
#         if bullets:
#             items = [ListItem(Paragraph(b, styles["CustomBodyText"]), leftIndent=12) for b in bullets]
#             story.append(ListFlowable(items, bulletType='bullet', start='circle'))
#             story.append(Spacer(1, 6))
#
#     doc.build(story)
#     pdf = buffer.getvalue()
#     buffer.close()
#     return pdf