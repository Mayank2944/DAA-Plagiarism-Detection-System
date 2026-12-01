# DAA Plagiarism Detection System

A Streamlit application for comparing the text in multiple documents. It extracts text from TXT, PDF, and DOCX files, calculates several similarity scores, and highlights matching passages and sentences for review.

> **Similarity scores are indicators of textual resemblance, not proof of plagiarism.** Review matches in context, including quotations, references, common terminology, and source attribution.

## Features

- Compare two or more documents in one analysis.
- Upload `.txt`, `.pdf`, and `.docx` files.
- Review Jaccard, Cosine, Longest Common Subsequence (LCS), and weighted Hybrid similarity scores.
- Inspect shared word sequences and similar sentence pairs.
- View a document similarity matrix and algorithm execution timings.
- Download a PDF report with comparison scores and matching text.
- Explore the built-in About, Algorithms, and How It Works pages.

## How the scores work

Text is lowercased and split into alphanumeric word tokens before comparison.

| Method | What it measures |
| --- | --- |
| Jaccard | Overlap between sets of consecutive three-word shingles (word sequences). |
| Cosine | Similarity between word-frequency vectors. |
| LCS | Longest common subsequence of tokens, normalized by the longer document. |
| Hybrid | Weighted combination: `0.40 × Jaccard + 0.35 × Cosine + 0.25 × LCS`. |
| Matching passages | Common word sequences (three-word shingles by default). |
| Sentence matching | Sentence pairs with a `SequenceMatcher` similarity of at least 80%. |

Scores are shown as percentages in the app. Passage and sentence matches provide details to help interpret the scores.

## Requirements

- Python 3.10 or newer
- pip

## Run locally

1. Clone the repository and open its folder:

   ```bash
   git clone <repository-url>
   cd DAA_Plagiarism_Detection_System
   ```

2. Create and activate a virtual environment:

   **Windows (PowerShell)**

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies and start the app:

   ```bash
   python -m pip install -r requirements.txt
   streamlit run app.py
   ```

4. Open the local URL printed by Streamlit, upload at least two documents, and start the analysis.

## Project structure

```text
.
├── algorithms/
│   └── similarity.py       # Tokenization and similarity algorithms
├── tests/                  # Algorithm and document-reader checks
├── utils/
│   └── document_reader.py  # TXT, PDF, and DOCX text extraction
├── app.py                  # Streamlit interface and PDF report generation
├── requirements.txt        # Python dependencies
└── .gitignore
```

## Limitations

- The application compares only the documents uploaded in a single session; it does not search the web or external databases.
- PDF text extraction depends on selectable text. Scanned image-only PDFs may need OCR before upload.
- Similarity can reflect shared templates, quotations, references, or standard terminology. Human review is necessary before drawing conclusions.
- LCS uses dynamic programming and can take substantially longer for large documents.
