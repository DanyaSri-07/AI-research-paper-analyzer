
import os
from dotenv import load_dotenv
from google import genai

from modules.pdf_reader import create_chunks

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ==========================================
# GEMINI CONNECTION
# ==========================================

def get_client():

    if not API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Please check your .env file."
        )

    return genai.Client(api_key=API_KEY)


def generate(prompt):

    client = get_client()

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text


# ==========================================
# STEP 1: EXTRACT INFORMATION FROM EACH SECTION
# ==========================================

def extract_section_information(section, section_number, total_sections):

    prompt = f"""
You are a professional research paper information extractor.

The paper can belong to ANY research domain.

This is section {section_number} of {total_sections}.

Read all the provided content carefully.

Extract the following information.

A. RESEARCH INFORMATION
- Research title, if available.
- Research objective.
- Research problem.
- Main research ideas.
- Proposed method.
- Methodology.
- Materials, tools and techniques.
- Algorithms and models.
- Datasets and sample sizes.
- Main findings.

B. ALL MEANINGFUL NUMERICAL VALUES

Extract numerical information reported in this section.

Look for:

1. Percentages and ratios.
2. Accuracy and error measurements.
3. Experimental measurements.
4. Scientific quantities.
5. Physical parameters.
6. Statistical values.
7. Financial measurements.
8. Medical measurements.
9. Engineering measurements.
10. Agricultural measurements.
11. Dataset sizes and sample counts.
12. Time and duration.
13. Temperature and pressure.
14. Distance, speed and energy.
15. Dosages and concentrations.
16. Model parameters.
17. Thresholds and coefficients.
18. Equations and numerical constants.
19. Comparison results.
20. Other domain-specific numerical information.

For every meaningful numerical value, provide:

- Parameter or metric name.
- Exact reported value.
- Unit.
- What it represents.
- Related experiment, dataset or model.
- Page number, if available.

C. PERFORMANCE METRICS

Extract all evaluation metrics used in the paper.

Do not assume the paper uses machine-learning metrics.

D. TECHNICAL TERMS

Extract important:
- Scientific terminology.
- Technical concepts.
- Abbreviations.
- Algorithms.
- Materials.
- Models.
- Methods.
- Domain-specific words.

Give a simple meaning for each term.

E. TABLES AND EXPERIMENTAL RESULTS

Extract numerical values and their labels from
the readable text of tables.

Keep comparisons and associated labels together.

F. IMPORTANT FINDINGS

Extract the actual findings reported by the authors.

STRICT RULES:

- Never invent numerical values.
- Never calculate unreported values.
- Preserve original units and notation.
- Distinguish measured results from recommendations.
- Ignore reference numbers and unrelated page numbers.
- Do not confuse equation numbers with experimental results.
- Keep the context of each value.
- Identify the source page wherever possible.
- If information is unavailable, state that it is not reported.

PAPER CONTENT:

{section}
"""

    return generate(prompt)


# ==========================================
# STEP 2: COMBINE EXTRACTED INFORMATION
# ==========================================

def merge_extractions(extractions):

    prompt = f"""
You are a research information consolidation expert.

Combine the following extracted information
from different sections of one research paper.

{extractions}

Your task:

1. Combine repeated findings carefully.
2. Preserve every distinct numerical result.
3. Preserve different values for different experiments.
4. Preserve all units and measurement labels.
5. Keep dataset and model information.
6. Retain page references.
7. Combine duplicate technical terms.
8. Do not remove important numerical findings.
9. Do not invent missing information.

Organize the consolidated information into:

- Research objective and problem.
- Proposed method and methodology.
- Important technical terms.
- All numerical values.
- Performance metrics.
- Experimental results.
- Limitations.
- Important findings.

Return concise but comprehensive information.
"""

    return generate(prompt)


# ==========================================
# STEP 3: CREATE FINAL RESEARCH REPORT
# ==========================================

def create_final_report(extracted_information):

    prompt = f"""
You are an expert research paper analyzer.

Create a complete but easy-to-understand report
from the extracted information below.

This paper may belong to ANY research domain.

SOURCE INFORMATION:

{extracted_information}

Follow EXACTLY this report structure.

## 1. PAPER SUMMARY

Explain the complete research paper in 2-3 simple lines.

Include:
- What the paper is about.
- What problem it addresses.
- What it contributes.

## 2. ABSTRACT

Explain the abstract in 2-3 simple lines.

Describe the main idea and purpose.

## 3. RESEARCH OBJECTIVE

Explain what the researchers wanted to achieve.

Use 2-3 simple lines.

## 4. AUTHOR'S PROPOSED METHOD

Explain what the authors proposed, developed or investigated.

Include the main approach and how it works.

Use 2-3 simple lines.

## 5. METHODOLOGY

Explain the research process.

Include:
- Techniques.
- Algorithms.
- Materials.
- Tools.
- Experiments.
- Datasets or samples.
- Important procedures.

Use short bullet points.

## 6. IMPORTANT TECHNICAL TERMS

Create this table:

| Technical Term | Simple Meaning | Purpose in the Paper |

Include important terms from the actual research domain.

Explain unfamiliar terms in simple English.

## 7. ALL REPORTED NUMERICAL VALUES

Create this table:

| Parameter / Value | Reported Value | Unit | Explanation | Page |

Include all meaningful numerical findings.

Include:
- Experimental measurements.
- Scientific parameters.
- Percentages.
- Statistical values.
- Sample sizes.
- Dataset sizes.
- Model parameters.
- Other domain-specific values.

Preserve exact values and units.

Do not invent values.

## 8. PERFORMANCE METRICS

Create this table:

| Metric | Reported Value | Experiment / Model | Explanation |

Include all reported evaluation metrics.

If multiple models or datasets are used,
show their results separately.

If no metrics are reported, state that.

## 9. RESULTS AND FINDINGS

Explain the important results.

Include the actual numerical findings
and explain what they mean.

Keep the explanation short and clear.

## 10. FUTURE ENHANCEMENTS

Suggest 3-5 possible improvements.

For each improvement explain:

- What can be improved?
- Why is it needed?
- How could it help future research?

Keep each explanation to 1-2 simple lines.

Clearly label these as suggestions,
not as results reported by the authors.

## 11. RESEARCH GAP

Explain:

- What limitations exist?
- What is missing?
- Which problems remain unsolved?
- What can future researchers investigate?

Separate paper-supported limitations from
new research opportunities suggested by you.

## 12. CONCLUSION

Explain the main contribution and outcome
of the research in 2-3 simple lines.

FINAL RULES:

- Use simple English.
- Use short explanations.
- Avoid long paragraphs.
- Use tables for numerical results.
- Preserve every reported value accurately.
- Never assume missing metrics.
- Never invent information.
- Include page references where available.
- Clearly state when information is not reported.
"""

    return generate(prompt)


# ==========================================
# MAIN PAPER ANALYSIS FUNCTION
# ==========================================

def analyze_paper(pages, progress_callback=None):

    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No readable paper content found.")

    extractions = []

    total = len(chunks)

    for index, section in enumerate(chunks, start=1):

        extracted = extract_section_information(
            section,
            index,
            total
        )

        extractions.append(extracted)

        if progress_callback:
            progress_callback(index / total * 70)

    # Consolidate in smaller groups for long papers.

    current = extractions

    while len(current) > 1:

        next_level = []

        for start in range(0, len(current), 4):

            group = current[start:start + 4]

            merged = merge_extractions(
                "\n\n".join(group)
            )

            next_level.append(merged)

        current = next_level

    consolidated = current[0]

    if progress_callback:
        progress_callback(85)

    final_report = create_final_report(consolidated)

    if progress_callback:
        progress_callback(100)

    return final_report


# ==========================================
# COMPARE PAPERS
# ==========================================

def compare_papers(papers):

    paper_summaries = []

    for paper in papers:

        pages = paper["pages"]

        analysis = analyze_paper(pages)

        paper_summaries.append(
            f"""
PAPER: {paper['name']}

{analysis}
"""
        )

    prompt = f"""
You are a professional research paper comparison expert.

Compare the following papers from any research domain.

{chr(10).join(paper_summaries)}

Provide:

## 1. Summary of Each Paper

## 2. Research Objective Comparison

## 3. Proposed Method Comparison

## 4. Methodology Comparison

## 5. Technical Terms Comparison

## 6. Numerical Values and Metrics Comparison

Create a table containing the reported values,
units, models or experiments.

Do not combine different measurement types
or units incorrectly.

## 7. Similarities

## 8. Differences

## 9. Advantages

## 10. Limitations

## 11. Possible Combined Improvements

## 12. New Research Opportunities

Use simple English and short explanations.

Never invent values or experimental results.
Clearly distinguish missing information.
"""

    return generate(prompt)


# ==========================================
# RESEARCH GAP DETECTION
# ==========================================

def detect_research_gap(paper_text):

    prompt = f"""
You are an expert research gap identification assistant.

Analyze this research paper from any domain.

PAPER CONTENT:

{paper_text}

Provide the following sections:

## 1. Main Research Problem

## 2. Existing Limitations

## 3. Missing Features or Methods

## 4. Unsolved Problems

## 5. Research Gaps Supported by the Paper

## 6. Future Improvements

## 7. Three Possible New Research Ideas

For each new idea explain:
- What can be developed?
- Why is it useful?
- What problem could it solve?

Use simple English.
Keep explanations short.
Do not invent paper findings.
Clearly distinguish evidence from suggestions.
"""

    return generate(prompt)
