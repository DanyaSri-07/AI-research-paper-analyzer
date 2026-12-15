# 🔬 AI Research Paper Analyzer

An AI-powered multidisciplinary academic research assistant built with **Streamlit** and **Google Gemini**. Upload PDF research papers to extract structured insights, numerical metrics, equations, technical terms, multi-paper comparisons, and research gaps—then export clean, formatted **PDF** and **Word (.docx)** reports.

---

## ✨ Features

- **📄 Single Paper Analysis:** Automatically extracts research objectives, abstract explanations, methodology, datasets, algorithms, technical terms, equations, and numerical metrics from any domain.
- **⇄ Compare Papers:** Upload two or more research papers to compare objectives, methodologies, inputs/outputs, experimental metrics, strengths, and limitations side-by-side.
- **🔍 Research Gap Finder:** Identifies paper-supported limitations, unanswered research questions, and potential new research topics for future work.
- **⬇ Professional Report Exports:** Download structured reports as **PDF** (with formatted multi-page tables) or **Word (.docx)** documents.

---

## 🛠️ Tech Stack

- **Frontend / UI:** [Streamlit](https://streamlit.io/)
- **AI Engine:** [Google GenAI SDK](https://pypi.org/project/google-genai/) (`gemini-3.5-flash-lite` with automatic fallback)
- **PDF Parsing & Generation:** `pypdf`, `reportlab`
- **Word Document Export:** `python-docx`
- **Data Handling:** `pandas`, `python-dotenv`

---

## 📁 Project Structure

```text
AI Research Paper/
├── modules/
│   ├── __init__.py          # Package initializer
│   ├── ai_analyzer.py       # Modular Gemini analysis, comparison & gap detection logic
│   └── pdf_reader.py        # PDF text extraction and page-aware chunking utilities
├── app.py                   # Main Streamlit web application & report generators
├── requirements.txt         # Python dependencies
├── .env                     # Environment variables (not committed to GitHub)
└── README.md                # Project documentation
