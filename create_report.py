from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Inches
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer


REPORT_PDF = Path("freight_rate_prediction_report.pdf")
REPORT_DOCX = Path("freight_rate_prediction_report.docx")
CHART_PATH = Path("scorer_results") / "candidate_december.png"


SECTIONS = [
    (
        "Validation Split",
        [
            "The labeled development file contains 48,000 rows from 2025-01-01 through 2025-10-31. Because the final prediction period is later in time, I used a chronological split instead of a random split.",
            "Training fold: 2025-01-01 through 2025-09-30, 43,147 rows",
            "Validation fold: 2025-10-01 through 2025-10-31, 4,853 rows",
            "This split better tests whether the model can generalize to future loads.",
        ],
    ),
    (
        "Data Quality and Cleaning",
        [
            "The training data had 300 missing weight values, 374 missing market_index values, and 292 non-positive weight values. The final validation data had 165 missing weight values, 249 missing market_index values, and 145 non-positive weight values.",
            "I cleaned negative weights by using their absolute value, treated zero weights as missing, and used median imputation for numeric fields. Categorical fields were one-hot encoded with unknown-category handling so unseen validation lanes would not break inference.",
        ],
    ),
    (
        "Feature Engineering",
        [
            "Date features: month, day of year, day of week",
            "Lane features: pickup, delivery, equipment, pickup-to-delivery route, route-equipment interaction",
            "Geography features: coordinate deltas and absolute coordinate deltas",
            "Transformations and interactions: log distance, log cleaned weight, distance times market index, distance times quote signal, market index times quote signal",
            "For the fixed December chart rows, coordinates were filled from the median city coordinates observed in the training data.",
        ],
    ),
    (
        "Model Choice",
        [
            "I selected a regularized Ridge regression model trained on log1p(posted_rate). This performed better than the tested gradient boosting setup on the October holdout, especially by mean absolute error, while staying simple, reproducible, and robust for the assessment data size.",
        ],
    ),
    (
        "Validation Results",
        [
            "On the October chronological holdout: MAE 102.32, RMSE 645.02, R2 0.8219.",
            "The final model was retrained on all 48,000 labeled rows before predicting the 12,000 final validation loads.",
        ],
    ),
]


def build_docx() -> None:
    document = Document()
    document.add_heading("Freight Rate Prediction Report", level=0)
    for heading, lines in SECTIONS:
        document.add_heading(heading, level=1)
        for line in lines:
            document.add_paragraph(line)
    document.add_heading("Fixed December Prediction Chart", level=1)
    document.add_picture(str(CHART_PATH), width=Inches(6.4))
    document.save(REPORT_DOCX)


def build_pdf() -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph("Freight Rate Prediction Report", styles["Title"]), Spacer(1, 12)]
    for heading, lines in SECTIONS:
        story.append(Paragraph(heading, styles["Heading2"]))
        if heading in {"Feature Engineering"}:
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(line, styles["BodyText"])) for line in lines],
                    bulletType="bullet",
                )
            )
        else:
            for line in lines:
                story.append(Paragraph(line, styles["BodyText"]))
                story.append(Spacer(1, 6))
    story.append(Paragraph("Fixed December Prediction Chart", styles["Heading2"]))
    story.append(Image(str(CHART_PATH), width=500, height=222))
    SimpleDocTemplate(str(REPORT_PDF), pagesize=letter).build(story)


def main() -> None:
    if not CHART_PATH.is_file():
        raise FileNotFoundError(f"chart not found: {CHART_PATH}")
    build_docx()
    build_pdf()
    print(f"Wrote {REPORT_DOCX}")
    print(f"Wrote {REPORT_PDF}")


if __name__ == "__main__":
    main()
