from __future__ import annotations

import html
import textwrap
import zipfile
from pathlib import Path

import pandas as pd


SLIDES = [
    (
        "Telecom Customer Churn Prediction",
        "Machine learning, SQL analytics, explainability, and retention strategy.",
    ),
    (
        "Business Problem",
        "Predict churn early and target retention investments to the right customers.",
    ),
    (
        "Data Foundation",
        "Customer profile, call, recharge, complaint, usage, billing, and network experience data.",
    ),
    (
        "Explainability",
        "SHAP and ELI5-style feature importance convert model predictions into business drivers.",
    ),
    (
        "Segments",
        "Loyal, At Risk, and Dormant customers receive different retention treatments.",
    ),
    (
        "Recommendations",
        "Prioritize service recovery, recharge nudges, bill protection, onboarding, and win-back campaigns.",
    ),
]


def write_reports(
    metrics: pd.DataFrame,
    segmented: pd.DataFrame,
    shap_report: pd.DataFrame,
    output_dir: Path,
    importance_report: pd.DataFrame | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    best = metrics.iloc[0]
    segment_counts = segmented["customer_segment"].value_counts().to_dict()
    has_real_shap = (
        not shap_report.empty
        and "mean_abs_shap" in shap_report.columns
        and shap_report["mean_abs_shap"].sum() > 0
    )
    driver_report = shap_report if has_real_shap or importance_report is None else importance_report
    top_drivers = driver_report.head(8)["feature"].tolist() if not driver_report.empty else []
    driver_method = "SHAP" if has_real_shap else "permutation importance"

    executive_summary = textwrap.dedent(f"""
    # Executive Summary: Telecom Customer Churn Analysis

    ## Model Outcome

    The best model is **{best['model']}** with test ROC-AUC of **{best['roc_auc']:.3f}**, accuracy of **{best['accuracy']:.3f}**, recall of **{best['recall']:.3f}**, and F1 score of **{best['f1']:.3f}**.

    ## Customer Portfolio

    Segment counts:

    - Loyal: {segment_counts.get('Loyal', 0)}
    - At Risk: {segment_counts.get('At Risk', 0)}
    - Dormant: {segment_counts.get('Dormant', 0)}

    ## Key Churn Drivers

    Top drivers from {driver_method}: {', '.join(top_drivers) if top_drivers else 'No feature importance output was available.'}

    ## Business Insights

    1. Customers with unresolved complaints and low network quality show materially higher churn risk.
    2. Usage, charges, and customer value segment separate high-risk customers strongly in this dataset.
    3. Short-tenure customers need onboarding journeys in the first 90 to 180 days.
    4. High service-call volume is a practical complaint proxy and should feed service recovery workflows.
    5. Dormant and high-risk customers need separate win-back and save treatments.

    ## Retention Recommendations

    - Create a service recovery queue for customers with open complaints and high churn score.
    - Use campaign uplift and offer-cost data to avoid spending retention budget on customers unlikely to respond.
    - Use bill shock alerts and right-plan recommendations for high bill pressure customers.
    - Launch early-life onboarding for customers with tenure under six months.
    - Route dormant customers to win-back campaigns with targeted offers.
    """)
    (output_dir / "executive_summary.md").write_text(
        executive_summary.strip() + "\n",
        encoding="utf-8",
    )

    presentation = _presentation_markdown(best)
    (output_dir / "presentation_content.md").write_text(
        presentation.strip() + "\n",
        encoding="utf-8",
    )
    _write_pptx(best, output_dir)


def _presentation_markdown(best: pd.Series) -> str:
    return f"""
    # PowerPoint Presentation Content With Speaker Notes

    ## Slide 1: Telecom Customer Churn Prediction
    Speaker notes: This project predicts customer churn and translates predictions into retention actions.

    ## Slide 2: Business Problem
    Speaker notes: Churn reduces recurring revenue, increases acquisition pressure, and weakens customer lifetime value.

    ## Slide 3: Data Foundation
    Speaker notes: We use customer profile, usage, call, recharge, complaint, and payment behavior features.

    ## Slide 4: SQL Analytics
    Speaker notes: SQL scripts analyze call duration, recharge frequency, complaint status, and aggregated usage.

    ## Slide 5: EDA Findings
    Speaker notes: Churn is concentrated among customers with lower tenure, weak network quality, complaints, and recharge inactivity.

    ## Slide 6: Machine Learning Models
    Speaker notes: Logistic Regression, Random Forest, Gradient Boosting, and XGBoost when available were compared with cross-validation.

    ## Slide 7: Best Model Performance
    Speaker notes: Best model is {best['model']} with ROC-AUC {best['roc_auc']:.3f}, recall {best['recall']:.3f}, and F1 {best['f1']:.3f}.

    ## Slide 8: Explainability
    Speaker notes: SHAP and ELI5-style permutation importance identify the highest-impact churn drivers.

    ## Slide 9: Customer Segments
    Speaker notes: Customers are classified as Loyal, At Risk, or Dormant to align actions with business reality.

    ## Slide 10: Retention Strategy
    Speaker notes: Match save offers to root causes: service recovery, recharge nudges, bill protection, onboarding, and win-back.

    ## Slide 11: Deployment Readiness
    Speaker notes: The trained model is saved with Joblib and outputs a scored customer file for CRM or BI activation.

    ## Slide 12: Next Steps
    Speaker notes: Connect to live billing and network data, monitor drift, and A/B test retention offers.
    """


def _write_pptx(best: pd.Series, output_dir: Path) -> None:
    try:
        from pptx import Presentation
        from pptx.util import Pt
    except Exception:
        _write_minimal_pptx(best, output_dir)
        return

    deck = Presentation()
    slides = [
        *SLIDES[:3],
        (
            "Best Model Performance",
            f"{best['model']} achieved ROC-AUC {best['roc_auc']:.3f} and recall {best['recall']:.3f}.",
        ),
        *SLIDES[3:],
    ]
    for title, body in slides:
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        frame = slide.placeholders[1].text_frame
        frame.text = body
        for paragraph in frame.paragraphs:
            paragraph.font.size = Pt(22)
        slide.notes_slide.notes_text_frame.text = f"Speaker notes: {body}"
    deck.save(output_dir / "telecom_churn_report.pptx")


def _write_minimal_pptx(best: pd.Series, output_dir: Path) -> None:
    """Write a simple valid PPTX without external dependencies."""
    slides = [
        *SLIDES[:3],
        (
            "Best Model Performance",
            f"{best['model']} achieved ROC-AUC {best['roc_auc']:.3f} and recall {best['recall']:.3f}.",
        ),
        *SLIDES[3:],
    ]
    output_path = output_dir / "telecom_churn_report.pptx"
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as deck:
        deck.writestr("[Content_Types].xml", _content_types(len(slides)))
        deck.writestr("_rels/.rels", _root_rels())
        deck.writestr("ppt/presentation.xml", _presentation_xml(len(slides)))
        deck.writestr("ppt/_rels/presentation.xml.rels", _presentation_rels(len(slides)))
        for index, (title, body) in enumerate(slides, start=1):
            deck.writestr(f"ppt/slides/slide{index}.xml", _slide_xml(title, body))


def _content_types(slide_count: int) -> str:
    slide_overrides = "\n".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, slide_count + 1)
    )
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
{slide_overrides}
</Types>'''


def _root_rels() -> str:
    return '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>'''


def _presentation_rels(slide_count: int) -> str:
    rels = "\n".join(
        f'<Relationship Id="rId{i}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
        f'Target="slides/slide{i}.xml"/>'
        for i in range(1, slide_count + 1)
    )
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
{rels}
</Relationships>'''


def _presentation_xml(slide_count: int) -> str:
    slide_ids = "\n".join(
        f'<p:sldId id="{255 + i}" r:id="rId{i}"/>' for i in range(1, slide_count + 1)
    )
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<p:sldIdLst>{slide_ids}</p:sldIdLst>
<p:sldSz cx="12192000" cy="6858000" type="wide"/>
<p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>'''


def _slide_xml(title: str, body: str) -> str:
    title = html.escape(str(title))
    body = html.escape(str(body))
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cSld><p:spTree>
<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>
<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
<p:spPr><a:xfrm><a:off x="685800" y="685800"/><a:ext cx="10668000" cy="914400"/></a:xfrm></p:spPr>
<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr sz="3600" b="1"/><a:t>{title}</a:t></a:r></a:p></p:txBody></p:sp>
<p:sp><p:nvSpPr><p:cNvPr id="3" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
<p:spPr><a:xfrm><a:off x="914400" y="2057400"/><a:ext cx="10363200" cy="2743200"/></a:xfrm></p:spPr>
<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr sz="2400"/><a:t>{body}</a:t></a:r></a:p></p:txBody></p:sp>
</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'''
