"""CSV and PDF exports of a single prediction (generated in memory, never stored)."""
import io
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table

DISCLAIMER = ("This is an educational machine-learning output on 9 measurements. It is NOT a laboratory "
              "result or certification and does not establish that water is safe or unsafe to drink.")


def result_to_csv(result: dict) -> bytes:
    row = {"timestamp_utc": result["timestamp_utc"], "model_version": result["model_version"],
           "predicted_label": result["label"], "predicted_class": result["predicted_class"]}
    row.update({f"model_score_{k}": round(v, 4) for k, v in result["probabilities"].items()})
    row.update({k: ("" if v is None else v) for k, v in result["inputs"].items()})
    row["imputed_fields"] = ";".join(result["imputed"])
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8")


def result_to_pdf(result: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="AquaGuard AI prediction summary")
    s = getSampleStyleSheet()
    parts = [Paragraph("AquaGuard AI - Prediction Summary", s["Title"]),
             Paragraph(f"Generated: {result['timestamp_utc']} | Model: {result['model_version']}", s["Normal"]),
             Spacer(1, 12),
             Paragraph(f"Model output: <b>{result['label']}</b> (dataset label {result['predicted_class']})", s["Heading3"]),
             Paragraph("Model scores (uncalibrated): " + ", ".join(
                 f"{k} {v:.1%}" for k, v in result["probabilities"].items()), s["Normal"]),
             Spacer(1, 12)]
    data = [["Parameter", "Value"]] + [[k, "blank (training median used)" if v is None else f"{v:g}"]
                                       for k, v in result["inputs"].items()]
    parts += [Table(data, hAlign="LEFT"), Spacer(1, 12), Paragraph(DISCLAIMER, s["Italic"])]
    doc.build(parts)
    return buf.getvalue()
