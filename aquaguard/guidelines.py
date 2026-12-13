"""Reference values from published drinking-water guidance, used for context only.

Only parameters with a published numeric reference are checked. Others are
reported as "no guideline". Values should be re-verified against the current
edition of each source before being relied on.
"""
GUIDELINES = {
    "ph": dict(low=6.5, high=8.5, unit="", kind="operational / aesthetic",
               source="WHO GDWQ (no health-based value); US EPA secondary standard 6.5–8.5"),
    "Solids": dict(low=None, high=1000.0, unit="mg/L", kind="taste / acceptability",
                   source="WHO GDWQ: TDS below ~600 mg/L good, above ~1000 mg/L increasingly unpalatable"),
    "Chloramines": dict(low=None, high=4.0, unit="mg/L", kind="health-based (disinfectant residual)",
                        source="US EPA MRDL 4 mg/L as Cl2 (WHO monochloramine guideline is 3 mg/L)"),
    "Sulfate": dict(low=None, high=250.0, unit="mg/L", kind="taste / acceptability",
                    source="US EPA secondary standard 250 mg/L (WHO: no health-based value)"),
    "Conductivity": dict(low=None, high=2500.0, unit="µS/cm", kind="indicator parameter",
                         source="EU Drinking Water Directive indicator value 2500 µS/cm at 20 °C"),
    "Trihalomethanes": dict(low=None, high=80.0, unit="µg/L", kind="health-based (total THMs)",
                            source="US EPA MCL 80 µg/L for total THMs (running annual average)"),
    "Turbidity": dict(low=None, high=1.0, unit="NTU", kind="treatment performance",
                      source="WHO: ideally below 1 NTU for effective disinfection; 5 NTU visible-acceptability limit"),
}
NO_GUIDELINE = {"Hardness": "No health-based guideline (aesthetic / scaling issue only).",
                "Organic_carbon": "No fixed numeric guideline; regulated via treatment requirements."}
UNITS = {"ph": "pH units", "Hardness": "mg/L", "Solids": "mg/L (TDS)", "Chloramines": "mg/L",
         "Sulfate": "mg/L", "Conductivity": "µS/cm", "Organic_carbon": "mg/L",
         "Trihalomethanes": "µg/L", "Turbidity": "NTU"}


def compare(inputs: dict) -> list[dict]:
    rows = []
    for f, v in inputs.items():
        g = GUIDELINES.get(f)
        if v is None:
            status, ref = "Not provided", ""
        elif g is None:
            status, ref = "No guideline", NO_GUIDELINE.get(f, "")
        else:
            out = (g["low"] is not None and v < g["low"]) or (g["high"] is not None and v > g["high"])
            status = "Outside reference" if out else "Within reference"
            lim = f"{g['low']:g}–{g['high']:g}" if g["low"] is not None else f"≤ {g['high']:g}"
            ref = f"{lim} {g['unit']} ({g['kind']}) — {g['source']}"
        rows.append({"Parameter": f, "Value": v, "Unit": UNITS[f], "Status": status, "Reference": ref})
    return rows
