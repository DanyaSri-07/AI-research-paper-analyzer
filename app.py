import os
import re
import json
import io
import html
import time
from datetime import datetime

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

load_dotenv()

APP_NAME = "AI Research Paper Analyzer"
GEMINI_MODEL = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. DARK PURPLE AND BLUE THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at top right, #21144b 0%, transparent 42%),
        linear-gradient(135deg, #090b18, #111329 55%, #10172e);
    color: #f5f3ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #15102c, #10182f);
    border-right: 1px solid #39305f;
}

[data-testid="stSidebar"] * {
    color: #eeeaff;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #d9c5ff;
    margin-bottom: 8px;
}

.subtitle {
    color: #aab8e9;
    font-size: 16px;
    line-height: 1.8;
}

.hero {
    padding: 38px;
    border: 1px solid #55438b;
    border-radius: 22px;
    background: linear-gradient(120deg, #211543, #17254c);
    margin: 15px 0 25px 0;
}

.hero h1 {
    color: #e4d4ff;
    font-size: 42px;
    font-weight: 800;
}

.hero p {
    color: #c1c9ed;
    font-size: 16px;
}

.section-card {
    background: linear-gradient(135deg, #1b1839, #182442);
    border: 1px solid #3e4275;
    border-radius: 16px;
    padding: 22px;
    margin: 12px 0;
}

.section-card h3 {
    color: #cbb4ff;
}

div.stButton > button {
    background: linear-gradient(90deg, #7546db, #3568e8);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 700;
    min-height: 45px;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #9368f0, #5486ff);
    color: white;
    border: 1px solid #a88cff;
}

.stTextInput input, .stTextArea textarea {
    background: #171b35;
    color: white;
    border: 1px solid #555184;
}

[data-testid="stFileUploader"] {
    background: #171b35;
    border: 1px dashed #7865c4;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stExpander"] {
    background: #151a32;
    border: 1px solid #3e4275;
    border-radius: 12px;
}

h1, h2, h3, h4 {
    color: #d9c5ff;
}

p, li, label {
    color: #e6e7f7;
}

.metric-box {
    background: #1c2040;
    border: 1px solid #514a8d;
    padding: 18px;
    border-radius: 13px;
    text-align: center;
}

.metric-value {
    font-size: 25px;
    color: #bca5ff;
    font-weight: 800;
}

.metric-label {
    font-size: 13px;
    color: #b8c3e8;
}

hr {
    border-color: #45406e;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "analyses" not in st.session_state:
    st.session_state.analyses = {}

if "comparison" not in st.session_state:
    st.session_state.comparison = None

if "gap_report" not in st.session_state:
    st.session_state.gap_report = None

if "last_report" not in st.session_state:
    st.session_state.last_report = None


# ============================================================
# 4. GEMINI API CONNECTION (WITH AUTO-RETRY & FALLBACK)
# ============================================================

def get_api_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()

    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "").strip()
        except Exception:
            key = ""

    return key


def get_gemini_client():
    api_key = get_api_key()

    if not api_key:
        api_key = st.session_state.get("manual_api_key", "")

    if not api_key:
        raise ValueError(
            "Gemini API key not found. Add GEMINI_API_KEY to your .env file."
        )

    return genai.Client(api_key=api_key)

def parse_safe_json(raw_text):
    """Clean and parse JSON even if the paper contained unescaped quotes or newlines."""
    text = re.sub(r"^```json\s*", "", raw_text.strip())
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # Extract the outermost JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]

    # 1. Try standard parsing with strict=False (allows raw control chars/newlines)
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass

    # 2. Remove trailing commas before } or ]
    fixed = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        return json.loads(fixed, strict=False)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON parsing failed ({e}). Please click Analyze again.")


def call_gemini(prompt, json_mode=True):
    client = get_gemini_client()

    config = {
        "temperature": 0.1,
        "max_output_tokens": 32768,
    }

    if json_mode:
        config["response_mime_type"] = "application/json"

    models_to_try = [
        GEMINI_MODEL,             # gemini-3.5-flash-lite
        "gemini-3-flash-preview",
        "gemini-3.1-pro-preview",
    ]

    last_error = None

    for model_name in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config
                )
                result = response.text
                if not result:
                    continue

                if not json_mode:
                    return result

                # Parse JSON inside the retry loop so if 1 response has malformed JSON, it retries cleanly
                return parse_safe_json(result)

            except Exception as e:
                last_error = e
                err_str = str(e)
                if "503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str:
                    time.sleep(2 * (attempt + 1))
                    continue
                elif "404" in err_str or "NOT_FOUND" in err_str:
                    break
                elif "JSON parsing failed" in err_str:
                    time.sleep(1)
                    continue
                else:
                    raise e

    raise ValueError(
        f"Analysis failed after retries. Please try again. Details: {last_error}"
    )


# ============================================================
# 5. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            content = page.extract_text() or ""
            if content.strip():
                pages.append(
                    f"\n--- PAGE {page_number} ---\n{content}"
                )
        except Exception:
            continue

    full_text = "\n".join(pages)

    if not full_text.strip():
        raise ValueError(
            "No readable text found. This PDF may be scanned. "
            "OCR support is required for scanned documents."
        )

    return full_text, len(reader.pages)


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# 6. UNIVERSAL RESEARCH PAPER ANALYSIS PROMPT
# ============================================================

def build_analysis_prompt(paper_text, filename):
    return f"""
You are an expert multidisciplinary academic research analyst.

Analyze the supplied research paper carefully.

IMPORTANT RULES:
1. Support all findings using the supplied paper.
2. Do not invent numerical values, methods, results or metrics.
3. Preserve the original units, symbols, abbreviations and terminology.
4. Work for ANY research domain.
5. Extract every identifiable numerical result, metric, parameter,
   dataset size, percentage, equation variable and experimental value
   visible in the supplied text.
6. For missing information write "Not reported in the paper".
7. Separate author-reported findings from your own suggestions.
8. Keep explanations simple, clear and useful.
9. Give short explanations, not unnecessarily long paragraphs.
10. Include page references or evidence excerpts whenever possible.
11. Do not assume a metric is applicable to every domain.
12. Do not interpret missing values as zero.
13. Do NOT include any HTML tags like <b>, <i>, or <br> in your JSON values.

Return ONLY valid JSON using this structure:

{{
  "paper_title": "",
  "authors": [],
  "publication_year": "",
  "domain": "",
  "sub_domain": "",
  "research_type": "",
  "research_objectives": [
    {{"objective": "", "explanation": ""}}
  ],
  "original_abstract": "",
  "abstract_explanation": "",
  "short_summary": "",
  "summary_explanation": "",
  "research_problem": "",
  "research_motivation": "",
  "research_questions": [],
  "proposed_method": "",
  "proposed_method_explanation": "",
  "methodology": [
    {{"step": "", "explanation": ""}}
  ],
  "input_data": [
    {{"name": "", "value": "", "unit": "", "description": ""}}
  ],
  "output_data": [
    {{"name": "", "value": "", "unit": "", "description": ""}}
  ],
  "datasets": [
    {{"name": "", "size": "", "description": ""}}
  ],
  "tools_and_technologies": [],
  "algorithms_and_models": [],
  "keywords": [],
  "technical_terms": [
    {{"term": "", "meaning": "", "role_in_paper": ""}}
  ],
  "equations_and_parameters": [
    {{"name": "", "symbol": "", "value": "", "unit": "", "meaning": ""}}
  ],
  "numerical_metrics": [
    {{
      "metric_name": "",
      "value": "",
      "unit": "",
      "context": "",
      "page_or_evidence": ""
    }}
  ],
  "experimental_results": [
    {{"finding": "", "value": "", "explanation": "", "evidence": ""}}
  ],
  "performance_analysis": "",
  "comparison_with_existing_methods": "",
  "advantages": [],
  "limitations": [],
  "research_gaps": [
    {{"gap": "", "reason": "", "evidence": ""}}
  ],
  "future_enhancements": [
    {{"enhancement": "", "explanation": "", "expected_benefit": ""}}
  ],
  "real_world_applications": [],
  "conclusion": "",
  "missing_information": [],
  "extraction_notes": ""
}}

METRIC INSTRUCTIONS:
- For cryptography: extract any reported key sizes, key space,
  entropy, NPCR, UACI, correlation coefficients, execution time,
  encryption/decryption time, throughput and security parameters.
  Only include them if the paper reports them.
- For machine learning: extract accuracy, precision, recall, F1,
  AUC, loss, dataset size, training time and other reported metrics.
- For medicine: extract sample size, sensitivity, specificity,
  confidence intervals, p-values, dosage and clinical outcomes
  when reported.
- For engineering: extract efficiency, error, power, load,
  dimensions, material parameters and test results when reported.
- For agriculture: extract yield, growth, soil, climate,
  resource and experimental measurements when reported.
- For other domains: identify the metrics, units, parameters
  and terminology relevant to that particular research field.
- Do not restrict extraction to these examples.

For every metric, preserve its exact value and unit.
If multiple values are reported, include separate entries.
Do not replace missing metrics with estimated values.

FILE NAME: {filename}

RESEARCH PAPER TEXT:
{paper_text}
"""


# ============================================================
# 7. MULTI-PAPER COMPARISON
# ============================================================

def compare_papers(papers):
    paper_content = ""

    for name, analysis in papers.items():
        paper_content += f"""
PAPER: {name}

TITLE: {analysis.get('paper_title', '')}
DOMAIN: {analysis.get('domain', '')}
OBJECTIVES: {analysis.get('research_objectives', [])}
METHOD: {analysis.get('proposed_method', '')}
METRICS: {analysis.get('numerical_metrics', [])}
RESULTS: {analysis.get('experimental_results', [])}
LIMITATIONS: {analysis.get('limitations', [])}
GAPS: {analysis.get('research_gaps', [])}

"""

    prompt = f"""
You are an academic research comparison expert.

Compare the following research papers.

Return valid JSON (do NOT include HTML tags):

{{
  "overall_comparison": "",
  "common_objectives": [],
  "methodological_differences": [],
  "common_methods": [],
  "input_comparison": [],
  "output_comparison": [],
  "metric_comparison": [
    {{
      "metric": "",
      "paper_values": "",
      "interpretation": ""
    }}
  ],
  "performance_comparison": "",
  "strengths_of_each_paper": [],
  "limitations_of_each_paper": [],
  "research_trends": [],
  "combined_research_gaps": [],
  "possible_combined_research": [],
  "conclusion": ""
}}

Compare only values actually reported.
Do not compare unrelated metrics as if they were equivalent.
Mention when papers use different datasets or experimental conditions.

PAPERS:
{paper_content}
"""

    return call_gemini(prompt)


# ============================================================
# 8. RESEARCH GAP FINDER
# ============================================================

def find_research_gaps(papers):
    content = json.dumps(papers, ensure_ascii=False, default=str)

    prompt = f"""
Act as a multidisciplinary research gap identification expert.

Analyze the supplied research papers.

Identify:
- Explicitly stated limitations.
- Unanswered research questions.
- Missing experiments.
- Dataset limitations.
- Methodological weaknesses.
- Underexplored variables.
- Opportunities for interdisciplinary research.
- Potential improvements.
- Possible new research topics.

Distinguish paper-supported gaps from your own proposed opportunities.

Return ONLY JSON (do NOT include HTML tags):

{{
  "research_domain": "",
  "existing_research_overview": "",
  "identified_gaps": [
    {{
      "gap": "",
      "supporting_evidence": "",
      "importance": "",
      "possible_solution": ""
    }}
  ],
  "unanswered_questions": [],
  "potential_research_topics": [
    {{
      "topic": "",
      "problem_statement": "",
      "proposed_approach": "",
      "expected_contribution": ""
    }}
  ],
  "recommended_future_work": [],
  "final_recommendation": ""
}}

PAPER ANALYSES:
{content}
"""

    return call_gemini(prompt)


# ============================================================
# 9. GENERAL DISPLAY FUNCTIONS
# ============================================================

def display_list(title, items):
    st.markdown(f"### {title}")

    if not items:
        st.info("Not reported in the paper.")
        return

    for item in items:
        if isinstance(item, dict):
            main = (
                item.get("name")
                or item.get("term")
                or item.get("objective")
                or item.get("finding")
                or item.get("gap")
                or item.get("enhancement")
                or item.get("step")
                or item.get("topic")
                or "Finding"
            )

            with st.expander(str(main)):
                for key, value in item.items():
                    if value not in (None, "", []):
                        st.markdown(
                            f"**{key.replace('_', ' ').title()}:** {value}"
                        )
        else:
            st.markdown(f"- {item}")


def display_text(title, value, explanation=None):
    st.markdown(f"### {title}")

    if value:
        st.write(value)
    else:
        st.info("Not reported in the paper.")

    if explanation:
        with st.expander("Brief explanation"):
            st.write(explanation)


# ============================================================
# 10. COMPLETE ANALYSIS DISPLAY
# ============================================================

def display_analysis(data):
    st.markdown(
        f"# 📄 {data.get('paper_title', 'Research Paper Analysis')}"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""<div class="metric-box">
            <div class="metric-value">{data.get('domain', 'N/A')}</div>
            <div class="metric-label">Research Domain</div></div>""",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""<div class="metric-box">
            <div class="metric-value">{data.get('publication_year', 'N/A')}</div>
            <div class="metric-label">Publication Year</div></div>""",
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""<div class="metric-box">
            <div class="metric-value">{data.get('research_type', 'N/A')}</div>
            <div class="metric-label">Research Type</div></div>""",
            unsafe_allow_html=True
        )

    st.divider()

    display_list("1. Research Objectives", data.get("research_objectives"))
    display_text(
        "2. Original Abstract",
        data.get("original_abstract"),
        data.get("abstract_explanation")
    )
    display_text(
        "3. Short Summary",
        data.get("short_summary"),
        data.get("summary_explanation")
    )
    display_text("4. Research Problem", data.get("research_problem"))
    display_text("5. Research Motivation", data.get("research_motivation"))
    display_list("6. Research Questions", data.get("research_questions"))

    display_text(
        "7. Author's Proposed Method",
        data.get("proposed_method"),
        data.get("proposed_method_explanation")
    )

    display_list("8. Methodology", data.get("methodology"))
    display_list("9. Input Data", data.get("input_data"))
    display_list("10. Output Data", data.get("output_data"))
    display_list("11. Datasets", data.get("datasets"))
    display_list("12. Tools and Technologies", data.get("tools_and_technologies"))
    display_list("13. Algorithms and Models", data.get("algorithms_and_models"))
    display_list("14. Keywords", data.get("keywords"))
    display_list("15. Technical Terms and Definitions", data.get("technical_terms"))
    display_list("16. Equations and Parameters", data.get("equations_and_parameters"))

    st.markdown("## 17. Numerical Values and Metrics")

    metrics = data.get("numerical_metrics", [])

    if metrics:
        st.dataframe(
            pd.DataFrame(metrics),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No numerical metrics were identified in the extracted text.")

    display_list("18. Experimental Results", data.get("experimental_results"))
    display_text("19. Performance Analysis", data.get("performance_analysis"))
    display_text(
        "20. Comparison with Existing Methods",
        data.get("comparison_with_existing_methods")
    )
    display_list("21. Advantages", data.get("advantages"))
    display_list("22. Limitations", data.get("limitations"))
    display_list("23. Research Gaps", data.get("research_gaps"))
    display_list("24. Future Enhancements", data.get("future_enhancements"))
    display_list("25. Real-World Applications", data.get("real_world_applications"))
    display_text("26. Conclusion", data.get("conclusion"))
    display_list("27. Missing Information", data.get("missing_information"))
    display_text("Extraction Notes", data.get("extraction_notes"))


# ============================================================
# 11. WORD REPORT GENERATOR
# ============================================================

def create_word_report(title, data):
    doc = Document()

    doc.add_heading(title, 0)
    doc.add_paragraph(
        "Generated by AI Research Paper Analyzer"
    )
    doc.add_paragraph(
        "Generated on: " + datetime.now().strftime("%d-%m-%Y %H:%M")
    )

    def add_content(key, value, level=1):
        if key.startswith("_"):
            return
        doc.add_heading(key.replace("_", " ").title(), level)

        if isinstance(value, list):
            if not value:
                doc.add_paragraph("Not reported in the paper.")
            elif all(isinstance(item, dict) for item in value):
                headers = list(value[0].keys())
                table = doc.add_table(rows=1, cols=len(headers))
                table.style = "Table Grid"
                hdr_cells = table.rows[0].cells
                for idx, h in enumerate(headers):
                    hdr_cells[idx].text = h.replace("_", " ").title()
                for item in value:
                    row_cells = table.add_row().cells
                    for idx, h in enumerate(headers):
                        clean_val = re.sub(r"<[^>]+>", "", str(item.get(h, "")))
                        row_cells[idx].text = clean_val
            else:
                for item in value:
                    clean_val = re.sub(r"<[^>]+>", "", str(item))
                    doc.add_paragraph(clean_val, style="List Bullet")

        elif isinstance(value, dict):
            for k, v in value.items():
                clean_val = re.sub(r"<[^>]+>", "", str(v))
                doc.add_paragraph(f"{k}: {clean_val}")

        else:
            clean_val = re.sub(r"<[^>]+>", "", str(value or "Not reported in the paper."))
            doc.add_paragraph(clean_val)

    if isinstance(data, dict):
        for key, value in data.items():
            add_content(key, value)

    output = io.BytesIO()
    doc.save(output)
    output.seek(0)
    return output.getvalue()


# ============================================================
# 12. PDF REPORT GENERATOR (CLEAN HTML + PROPER TABLES)
# ============================================================

def sanitize_pdf_text(text):
    """Strip any stray HTML tags and safely escape special characters for ReportLab."""
    if text is None:
        return ""
    cleaned = re.sub(r"<br\s*/?>", "\n", str(text), flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    return html.escape(cleaned).replace("\n", "<br />")


def build_pdf_table(dict_list, styles, available_width):
    """Convert a list of dictionaries into a styled, multi-page ReportLab Table."""
    headers = []
    for item in dict_list:
        for k in item.keys():
            if k not in headers:
                headers.append(k)

    header_style = ParagraphStyle(
        name="TableHeaderStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.whitesmoke,
    )

    cell_style = ParagraphStyle(
        name="TableCellStyle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor("#1e293b"),
    )

    table_rows = [
        [Paragraph(html.escape(h.replace("_", " ").title()), header_style) for h in headers]
    ]

    for item in dict_list:
        row = []
        for h in headers:
            cell_text = sanitize_pdf_text(item.get(h, ""))
            row.append(Paragraph(cell_text, cell_style))
        table_rows.append(row)

    num_cols = len(headers)
    if num_cols == 5 and "metric_name" in headers:
        weights = [0.24, 0.14, 0.12, 0.32, 0.18]
        col_widths = [available_width * w for w in weights]
    elif num_cols == 5 and "symbol" in headers:
        weights = [0.22, 0.12, 0.16, 0.14, 0.36]
        col_widths = [available_width * w for w in weights]
    elif num_cols == 2:
        col_widths = [available_width * 0.32, available_width * 0.68]
    elif num_cols == 3:
        col_widths = [available_width * 0.25, available_width * 0.40, available_width * 0.35]
    elif num_cols == 4:
        col_widths = [available_width * 0.22, available_width * 0.18, available_width * 0.15, available_width * 0.45]
    else:
        col_widths = [available_width / num_cols] * num_cols

    table = Table(table_rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4c2f91")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f1fb")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
    ]))

    return table


def create_pdf_report(title, data):
    output = io.BytesIO()
    margin = 40
    available_width = A4[0] - (2 * margin)

    pdf = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=margin,
        leftMargin=margin,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="MainTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#6741b9"),
        alignment=TA_CENTER,
        fontSize=20,
        leading=25
    ))

    styles.add(ParagraphStyle(
        name="SectionTitle",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#53349b"),
        spaceBefore=14,
        spaceAfter=7
    ))

    styles.add(ParagraphStyle(
        name="CleanBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1e293b")
    ))

    story = [
        Paragraph(sanitize_pdf_text(title), styles["MainTitle"]),
        Spacer(1, 10),
        Paragraph(
            f"Generated by AI Research Paper Analyzer | {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            styles["CleanBody"]
        ),
        Spacer(1, 16)
    ]

    for key, value in data.items():
        if key.startswith("_"):
            continue

        heading = key.replace("_", " ").title()
        story.append(Paragraph(html.escape(heading), styles["SectionTitle"]))

        if isinstance(value, list):
            if not value:
                story.append(Paragraph("Not reported in the paper.", styles["CleanBody"]))
            elif all(isinstance(item, dict) for item in value):
                story.append(build_pdf_table(value, styles, available_width))
            else:
                for item in value:
                    clean_item = sanitize_pdf_text(item)
                    story.append(Paragraph(f"&bull; {clean_item}", styles["CleanBody"]))
                    story.append(Spacer(1, 4))

        elif isinstance(value, dict):
            dict_rows = [{"Field": k.replace("_", " ").title(), "Details": v} for k, v in value.items()]
            story.append(build_pdf_table(dict_rows, styles, available_width))

        else:
            clean_val = sanitize_pdf_text(value or "Not reported in the paper.")
            story.append(Paragraph(clean_val, styles["CleanBody"]))

        story.append(Spacer(1, 8))

    pdf.build(story)
    output.seek(0)
    return output.getvalue()


# ============================================================
# 13. SIDEBAR - ONLY FIVE NAVIGATION ITEMS
# ============================================================

with st.sidebar:
    st.markdown("## 🔬 Research Analyzer")
    st.caption("AI-powered academic research assistant")
    st.divider()

    pages = [
        "Home",
        "Single Paper Analysis",
        "Compare Papers",
        "Gap Finder",
        "Download Reports"
    ]

    for page in pages:
        if st.button(
            page,
            key="nav_" + page,
            use_container_width=True
        ):
            st.session_state.page = page
            st.rerun()

    st.divider()

    st.markdown("### ⚙️ API Settings")

    if not get_api_key():
        manual_key = st.text_input(
            "Gemini API Key",
            type="password",
            key="manual_api_key"
        )
        if manual_key:
            st.success("API key entered for this session.")

    st.caption(f"Model: {GEMINI_MODEL}")
    st.caption("Powered by Google Gemini")


# ============================================================
# 14. HOME PAGE
# ============================================================

if st.session_state.page == "Home":

    st.markdown(
        '<div class="hero">'
        '<h1>AI Research Paper Analyzer</h1>'
        '<p>Understand research papers. Extract scientific values. '
        'Discover new research opportunities.</p>'
        '<p>Analyze papers from any academic domain with AI.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Welcome to Your Research Workspace")

    st.markdown(
        '<p class="subtitle">A professional research assistant '
        'for students, researchers and academic developers.</p>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            '<div class="section-card"><h3>📄 Single Paper Analysis</h3>'
            '<p>Extract objectives, methods, metrics, results, '
            'keywords and technical terms.</p></div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-card"><h3>🔍 Research Gap Finder</h3>'
            '<p>Discover limitations, unanswered questions and '
            'potential future research.</p></div>',
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            '<div class="section-card"><h3>⇄ Compare Papers</h3>'
            '<p>Compare multiple papers, methodologies, datasets '
            'and experimental results.</p></div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-card"><h3>⬇ Download Reports</h3>'
            '<p>Export research analysis into professional '
            'PDF and Word reports.</p></div>',
            unsafe_allow_html=True
        )

    st.write("")

    if st.button("🚀 START NOW", use_container_width=True):
        st.session_state.page = "Single Paper Analysis"
        st.rerun()


# ============================================================
# 15. SINGLE PAPER ANALYSIS PAGE
# ============================================================

elif st.session_state.page == "Single Paper Analysis":

    st.markdown("# 📄 Single Paper Analysis")
    st.write(
        "Upload a PDF research paper to receive a structured "
        "multidisciplinary analysis."
    )

    uploaded_file = st.file_uploader(
        "Upload Research Paper (PDF)",
        type=["pdf"],
        key="single_pdf"
    )

    if uploaded_file:
        st.success(f"Selected: {uploaded_file.name}")

        if st.button("🔬 Analyze Research Paper", use_container_width=True):

            try:
                with st.spinner("Extracting PDF text..."):
                    paper_text, page_count = extract_pdf_text(uploaded_file)

                st.info(
                    f"PDF pages: {page_count} | "
                    f"Extracted characters: {len(paper_text):,}"
                )

                if len(paper_text) > 90000:
                    st.warning(
                        "This first version analyzes up to 90,000 "
                        "characters per paper. Some later pages may "
                        "not be included. Chunk-based full-document "
                        "analysis can be added for very long papers."
                    )

                text_for_ai = paper_text[:90000]

                with st.spinner(
                    "Gemini is analyzing objectives, methods, "
                    "technical terms and numerical values..."
                ):
                    prompt = build_analysis_prompt(
                        text_for_ai,
                        uploaded_file.name
                    )

                    result = call_gemini(prompt)

                result["_filename"] = uploaded_file.name
                result["_page_count"] = page_count

                st.session_state.analyses[uploaded_file.name] = result
                st.session_state.last_report = result

                st.success("Research paper analysis completed!")

            except Exception as e:
                st.error(f"Analysis error: {str(e)}")

    if uploaded_file and uploaded_file.name in st.session_state.analyses:
        display_analysis(
            st.session_state.analyses[uploaded_file.name]
        )


# ============================================================
# 16. COMPARE PAPERS PAGE
# ============================================================

elif st.session_state.page == "Compare Papers":

    st.markdown("# ⇄ Compare Research Papers")

    st.write(
        "Upload two or more papers and compare their research "
        "objectives, methods, inputs, outputs and results."
    )

    compare_files = st.file_uploader(
        "Upload 2 or more research papers",
        type=["pdf"],
        accept_multiple_files=True,
        key="compare_pdfs"
    )

    if compare_files:
        st.info(f"{len(compare_files)} paper(s) selected.")

    if st.button("📊 Compare Papers", use_container_width=True):

        if not compare_files or len(compare_files) < 2:
            st.warning("Please upload at least two research papers.")

        else:
            try:
                collected = {}

                with st.spinner("Extracting and analyzing papers..."):
                    for file in compare_files:
                        if file.name in st.session_state.analyses:
                            collected[file.name] = (
                                st.session_state.analyses[file.name]
                            )
                        else:
                            text, pages = extract_pdf_text(file)

                            prompt = build_analysis_prompt(
                                text[:90000],
                                file.name
                            )

                            analysis = call_gemini(prompt)
                            analysis["_filename"] = file.name

                            collected[file.name] = analysis
                            st.session_state.analyses[file.name] = analysis

                with st.spinner("Comparing all research papers..."):
                    comparison = compare_papers(collected)

                st.session_state.comparison = comparison
                st.session_state.last_report = comparison

                st.success("Comparison completed!")

            except Exception as e:
                st.error(f"Comparison error: {str(e)}")

    if st.session_state.comparison:
        st.markdown("## Comparison Results")

        comparison = st.session_state.comparison

        for key, value in comparison.items():
            display_list(
                key.replace("_", " ").title(),
                value if isinstance(value, list) else [value]
            )


# ============================================================
# 17. GAP FINDER PAGE
# ============================================================

elif st.session_state.page == "Gap Finder":

    st.markdown("# 🔍 Research Gap Finder")

    st.write(
        "Identify research gaps from papers already analyzed "
        "or upload papers directly."
    )

    gap_files = st.file_uploader(
        "Upload papers for gap analysis (optional)",
        type=["pdf"],
        accept_multiple_files=True,
        key="gap_pdfs"
    )

    if st.button("Find Research Gaps", use_container_width=True):

        try:
            gap_papers = {}

            for name, analysis in st.session_state.analyses.items():
                gap_papers[name] = analysis

            if gap_files:
                with st.spinner("Analyzing uploaded papers..."):
                    for file in gap_files:
                        text, pages = extract_pdf_text(file)

                        analysis = call_gemini(
                            build_analysis_prompt(
                                text[:90000],
                                file.name
                            )
                        )

                        gap_papers[file.name] = analysis
                        st.session_state.analyses[file.name] = analysis

            if not gap_papers:
                st.warning(
                    "Analyze or upload at least one research paper first."
                )
            else:
                with st.spinner("Identifying research gaps..."):
                    gaps = find_research_gaps(gap_papers)

                st.session_state.gap_report = gaps
                st.session_state.last_report = gaps

                st.success("Research gap analysis completed!")

        except Exception as e:
            st.error(f"Gap analysis error: {str(e)}")

    if st.session_state.gap_report:
        gaps = st.session_state.gap_report

        display_text(
            "Research Domain",
            gaps.get("research_domain")
        )

        display_text(
            "Existing Research Overview",
            gaps.get("existing_research_overview")
        )

        display_list(
            "Identified Research Gaps",
            gaps.get("identified_gaps")
        )

        display_list(
            "Unanswered Questions",
            gaps.get("unanswered_questions")
        )

        display_list(
            "Potential Research Topics",
            gaps.get("potential_research_topics")
        )

        display_list(
            "Recommended Future Work",
            gaps.get("recommended_future_work")
        )

        display_text(
            "Final Recommendation",
            gaps.get("final_recommendation")
        )


# ============================================================
# 18. DOWNLOAD REPORTS PAGE
# ============================================================

elif st.session_state.page == "Download Reports":

    st.markdown("# ⬇ Download Research Reports")

    available = {}

    available.update(st.session_state.analyses)

    if st.session_state.comparison:
        available["Paper Comparison"] = st.session_state.comparison

    if st.session_state.gap_report:
        available["Research Gap Report"] = st.session_state.gap_report

    if not available:
        st.warning(
            "No reports are available yet. Analyze papers first."
        )

    else:
        selected = st.selectbox(
            "Select report",
            list(available.keys())
        )

        report_data = available[selected]

        st.markdown("### Report Preview")

        st.json(report_data, expanded=False)

        safe_name = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            selected
        )

        col1, col2 = st.columns(2)

        with col1:
            word_bytes = create_word_report(
                selected,
                report_data
            )

            st.download_button(
                "📘 Download Word Report",
                data=word_bytes,
                file_name=f"{safe_name}_Report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True
            )

        with col2:
            pdf_bytes = create_pdf_report(
                selected,
                report_data
            )

            st.download_button(
                "📕 Download PDF Report",
                data=pdf_bytes,
                file_name=f"{safe_name}_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )


# ============================================================
# 19. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#9ca9d6;padding:15px;">
        AI Research Paper Analyzer |
        Powered by Google Gemini |
        Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True
)