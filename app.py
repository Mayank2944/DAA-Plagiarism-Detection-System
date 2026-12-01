
import streamlit as st
import pandas as pd
import time
from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from itertools import combinations

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether
)

from utils.document_reader import read_document

from algorithms.similarity import (
    jaccard_similarity,
    cosine_similarity,
    lcs_similarity,
    hybrid_similarity,
    find_matching_passages,
    find_matching_sentences
)


# ==========================================
# PDF REPORT GENERATOR
# ==========================================

def create_plagiarism_report(documents, results, performance_df, average_similarity):
    """Create a downloadable PDF containing the current comparison results."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="Plagiarism Detection Analysis Report",
        author="DAA Plagiarism Detection System"
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"],
        fontName="Helvetica-Bold", fontSize=21, leading=26,
        textColor=colors.HexColor("#3A2D28"), alignment=TA_LEFT,
        spaceAfter=5
    ))
    styles.add(ParagraphStyle(
        name="SectionHeading", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=13, leading=17,
        textColor=colors.HexColor("#3A2D28"), spaceBefore=12,
        spaceAfter=6
    ))
    styles.add(ParagraphStyle(
        name="SmallCell", parent=styles["BodyText"],
        fontName="Helvetica", fontSize=8, leading=10,
        textColor=colors.HexColor("#342923")
    ))
    styles.add(ParagraphStyle(
        name="SmallCellBold", parent=styles["SmallCell"],
        fontName="Helvetica-Bold"
    ))

    story = []
    story.append(Paragraph("Plagiarism Detection Analysis Report", styles["ReportTitle"]))
    story.append(Paragraph(
        "Design and Analysis of Algorithms · Generated " + datetime.now().strftime("%d %B %Y, %I:%M %p"),
        styles["BodyText"]
    ))
    story.append(Spacer(1, 8))
    story.append(Paragraph("1. Analysis Overview", styles["SectionHeading"]))

    overview = [
        ["Documents analyzed", str(len(documents)), "Document comparisons", str(len(results))],
        ["Average Hybrid Similarity", f"{average_similarity:.2f}%", "Algorithms / techniques", "6"],
    ]
    overview_table = Table(overview, colWidths=[42*mm, 35*mm, 45*mm, 35*mm])
    overview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1EDE6")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#342923")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#D1C7BD")),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(overview_table)

    story.append(Paragraph("2. Documents Included", styles["SectionHeading"]))
    for number, item in enumerate(documents, start=1):
        story.append(Paragraph(f"{number}. {escape(item['name'])} — {len(item['text']):,} characters", styles["BodyText"]))

    story.append(Paragraph("3. Similarity Comparison Results", styles["SectionHeading"]))
    comparison_data = [["Document Pair", "Jaccard", "Cosine", "LCS", "Hybrid"]]
    for item in results:
        pair = f"{item['Document 1']} ↔ {item['Document 2']}"
        comparison_data.append([
            Paragraph(escape(pair), styles["SmallCell"]),
            f"{item['Jaccard (%)']:.2f}%",
            f"{item['Cosine (%)']:.2f}%",
            f"{item['LCS (%)']:.2f}%",
            f"{item['Hybrid (%)']:.2f}%",
        ])
    comparison_table = Table(comparison_data, repeatRows=1, colWidths=[105*mm, 27*mm, 27*mm, 27*mm, 27*mm])
    comparison_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3A2D28")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#D1C7BD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F3EE")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(comparison_table)

    story.append(Paragraph("4. Matching Passages and Sentences", styles["SectionHeading"]))
    for item in results:
        pair_title = f"{escape(item['Document 1'])} ↔ {escape(item['Document 2'])} ({item['Hybrid (%)']:.2f}% hybrid similarity)"
        story.append(Paragraph(pair_title, styles["Heading4"]))
        passages = item.get("Matching Passages", [])
        if passages:
            story.append(Paragraph("<b>Common word sequences:</b>", styles["SmallCell"]))
            for passage in passages[:40]:
                story.append(Paragraph("• " + escape(str(passage)), styles["SmallCell"]))
            if len(passages) > 40:
                story.append(Paragraph(f"Additional {len(passages) - 40} passages omitted from this report.", styles["SmallCell"]))
        else:
            story.append(Paragraph("No common word sequences were detected.", styles["SmallCell"]))

        sentences = item.get("Matching Sentences", [])
        if sentences:
            story.append(Spacer(1, 3))
            story.append(Paragraph("<b>Similar sentence pairs:</b>", styles["SmallCell"]))
            for match in sentences[:25]:
                story.append(Paragraph(
                    f"• ({match['similarity']:.2f}%) {escape(str(match['sentence_1']))} / {escape(str(match['sentence_2']))}",
                    styles["SmallCell"]
                ))
            if len(sentences) > 25:
                story.append(Paragraph(f"Additional {len(sentences) - 25} sentence matches omitted from this report.", styles["SmallCell"]))
        else:
            story.append(Paragraph("No sentence pairs met the matching threshold.", styles["SmallCell"]))
        story.append(Spacer(1, 7))

    story.append(Paragraph("5. Algorithm Performance", styles["SectionHeading"]))
    perf_data = [[str(column) for column in performance_df.columns]]
    for row in performance_df.itertuples(index=False, name=None):
        perf_data.append([Paragraph(escape(str(value)), styles["SmallCell"]) if isinstance(value, str) else f"{value:.4f}" for value in row])
    perf_table = Table(perf_data, repeatRows=1)
    perf_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3A2D28")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#D1C7BD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F3EE")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(perf_table)

    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Interpretation note: Similarity scores indicate textual resemblance and should not be treated as definitive proof of plagiarism. Review matching text in context, including quotations, references, common terminology and source attribution.",
        styles["SmallCell"]
    ))

    def add_page_number(canvas, document_template):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#87796F"))
        canvas.drawRightString(landscape(A4)[0] - 15*mm, 8*mm, f"Page {document_template.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    buffer.seek(0)
    return buffer.getvalue()


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Plagiarism Detection System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# NEUTRAL UI THEME (VISUAL ONLY)
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --ink: #342923;
    --ink-soft: #55483F;
    --taupe: #A48374;
    --sand: #CBAD8D;
    --line: #D1C7BD;
    --surface: #FFFFFF;
    --canvas: #F1EDE6;
    --canvas-deep: #EBE3DB;
    --muted: #87796F;
}

/* Page canvas and typography */
.stApp { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"] { background: rgba(241,237,230,.96); }
.block-container { max-width: 1380px; padding: 2.1rem 3rem 4rem; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { color: var(--ink) !important; letter-spacing: -.035em; }
h1 { font-family: 'Playfair Display', Georgia, serif !important; font-weight: 500 !important; font-size: 3.35rem !important; }
h2 { font-size: 1.55rem !important; font-weight: 600 !important; }
h3 { font-size: 1.12rem !important; font-weight: 600 !important; }
p, label, .stMarkdown { color: var(--ink-soft); }
small, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #3A2D28 !important; border-right: 1px solid #5B4A40; min-width: 260px !important; }
section[data-testid="stSidebar"] > div { background: #3A2D28 !important; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #E9E1D9 !important; }
section[data-testid="stSidebar"] hr { border-color: #756156 !important; }
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: .42rem; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    display: flex; align-items: center; padding: .68rem .78rem; border-radius: 9px;
    border: 1px solid transparent; background: transparent; color: #F1EDE6 !important;
    transition: background .15s ease, border-color .15s ease;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: #514139; border-color: #756156; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #E9DED2 !important; border-color: #D1C7BD !important; color: #3A2D28 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) span { color: #3A2D28 !important; font-weight: 700; }
section[data-testid="stSidebar"] [data-testid="stRadio"] input { accent-color: #A48374; }
.sidebar-brand { font-family: 'Playfair Display', Georgia, serif; font-size: 1.65rem; font-weight: 600; color: #F1EDE6; line-height: 1.15; }
.sidebar-caption { color: #D1C7BD; font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; margin-top: .55rem; }
.sidebar-label { color: #CBAD8D; font-size: .68rem; letter-spacing: .16em; font-weight: 700; text-transform: uppercase; margin: .35rem 0 .65rem; }
.sidebar-item { color: #F1EDE6; font-size: .9rem; padding: .38rem 0; border-bottom: 1px solid rgba(255,255,255,.07); }

/* Hero */
.hero-wrap { padding: .55rem 0 1.35rem; }
.hero-kicker { color: var(--taupe); font-size: .68rem; font-weight: 700; letter-spacing: .22em; text-transform: uppercase; margin-bottom: .55rem; }
.hero-subtitle { color: #76685E; font-size: 1.08rem; line-height: 1.65; max-width: 760px; margin-top: -.55rem; }
.hero-rule { height: 1px; background: linear-gradient(90deg, #CBAD8D, #D1C7BD 55%, transparent); margin-top: 1.5rem; }
.section-kicker { color: var(--taupe); font-size: .67rem; font-weight: 700; letter-spacing: .19em; text-transform: uppercase; margin: .15rem 0 .25rem; }

/* Upload control */
[data-testid="stFileUploader"] { background: var(--surface); border: 1px dashed #B9A393; border-radius: 14px; padding: 1.05rem 1.15rem; }
[data-testid="stFileUploader"] section { background: transparent; }
[data-testid="stFileUploader"] section > div { gap: .35rem; }
[data-testid="stFileUploader"] button { background: #F1EBE4 !important; color: var(--ink) !important; border: 1px solid #D9CFC6 !important; border-radius: 7px !important; font-weight: 600 !important; }
[data-testid="stFileUploader"] button:hover { background: #E8DED5 !important; border-color: #B9A393 !important; }

/* Buttons */
.stButton > button, button[kind="primary"] { background: var(--ink) !important; color: #FBF9F6 !important; border: 1px solid var(--ink) !important; border-radius: 8px !important; padding: .62rem 1.15rem !important; min-height: 2.65rem; font-weight: 600 !important; box-shadow: none !important; transition: background .18s ease, transform .18s ease; }
.stButton > button:hover, button[kind="primary"]:hover { background: #59483E !important; border-color: #59483E !important; transform: translateY(-1px); }
.stButton > button:focus { box-shadow: 0 0 0 2px var(--canvas), 0 0 0 4px var(--sand) !important; }

/* Metrics and result surfaces */
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.15rem; box-shadow: 0 2px 8px rgba(52,41,35,.025); }
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .78rem !important; }
[data-testid="stMetricValue"] { color: var(--ink) !important; font-weight: 600 !important; }
[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; margin-bottom: .55rem; }
[data-testid="stExpander"] summary { font-weight: 600; color: var(--ink); }
[data-testid="stDataFrame"] { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: .25rem; }
[data-testid="stAlert"] { border-radius: 10px; border: 1px solid var(--line); }
[data-testid="stProgressBar"] > div > div { background: var(--taupe); }

/* Dividers and charts */
hr { border-color: var(--line) !important; margin: 1.5rem 0 !important; }
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: .6rem; }
.js-plotly-plot { background: var(--surface); }

/* Responsive spacing */
@media (max-width: 900px) {
    .block-container { padding: 1.35rem 1.15rem 2.5rem; }
    h1 { font-size: 2.45rem !important; }
}
</style>
""", unsafe_allow_html=True)

# Sidebar branding and page navigation
with st.sidebar:
    st.markdown("""
    <div class="brand-row">
      <svg width="48" height="48" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Document search logo">
        <path d="M15 6H37L51 20V56H15V6Z" stroke="#F1EDE6" stroke-width="3" stroke-linejoin="round"/>
        <path d="M37 6V20H51" stroke="#F1EDE6" stroke-width="3" stroke-linejoin="round"/>
        <path d="M23 31H41M23 39H37" stroke="#D1C7BD" stroke-width="2.8" stroke-linecap="round"/>
        <circle cx="46" cy="46" r="10" fill="#3A2D28" stroke="#CBAD8D" stroke-width="3"/>
        <path d="M53.5 53.5L60 60" stroke="#CBAD8D" stroke-width="4" stroke-linecap="round"/>
      </svg>
      <div><div class="sidebar-brand">DAA</div><div class="brand-subtitle">Plagiarism Detection<br>System</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="sidebar-label">Navigation</div>', unsafe_allow_html=True)
    selected_page = st.radio(
        "Navigate",
        ["Analysis", "About", "Algorithms", "How It Works"],
        format_func=lambda page: {
            "Analysis": "⌂   Analysis",
            "About": "ⓘ   About",
            "Algorithms": "⚙   Algorithms",
            "How It Works": "▤   How It Works"
        }[page],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown('<div class="sidebar-label">Supported formats</div>', unsafe_allow_html=True)
    st.markdown("TXT &nbsp; · &nbsp; PDF &nbsp; · &nbsp; DOCX", unsafe_allow_html=True)
    st.divider()
    st.caption("Design & Analysis of Algorithms · Academic project")

# Extra sidebar and logo styling
st.markdown("""
<style>
.brand-row { display:flex; align-items:center; gap:13px; padding:.35rem .1rem .7rem; }
.brand-subtitle { color:#D8CEC5; font-size:.78rem; line-height:1.45; margin-top:.18rem; }
.page-intro { background:#FFFFFF; border:1px solid #D1C7BD; border-left:4px solid #A48374; border-radius:12px; padding:1.15rem 1.35rem; margin:.8rem 0 1.2rem; }
.info-card { background:#FFFFFF; border:1px solid #D1C7BD; border-radius:12px; padding:1rem 1.1rem; min-height:125px; }
.info-card h3 { margin-top:0; }
</style>
""", unsafe_allow_html=True)





if selected_page == "About":
    st.markdown('<div class="hero-kicker">Project overview</div>', unsafe_allow_html=True)
    st.title("About the Project")
    st.markdown("""
    <div class="page-intro">
      <h3>Plagiarism Detection System</h3>
      <p>A Design and Analysis of Algorithms project that compares uploaded documents and identifies textual similarities using multiple algorithmic techniques.</p>
    </div>
    """, unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="info-card"><h3>Purpose</h3><p>Help users examine similarities across TXT, PDF and DOCX documents, review common passages, and understand how different algorithms measure textual overlap.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="info-card"><h3>Project approach</h3><p>The system combines set-based, frequency-based and dynamic-programming techniques, then presents a hybrid score alongside detailed matching evidence.</p></div>', unsafe_allow_html=True)
    st.subheader("Core capabilities")
    st.markdown("- Compare two or more documents in one analysis\n- Calculate Jaccard, Cosine, LCS and Hybrid similarity scores\n- Identify common word sequences and similar sentences\n- Display a document similarity matrix\n- Measure algorithm execution time")
    st.info("Important: similarity scores indicate textual overlap; they are not, by themselves, a definitive finding of plagiarism. Results should be reviewed in context.")

elif selected_page == "Algorithms":
    st.markdown('<div class="hero-kicker">Methods and techniques</div>', unsafe_allow_html=True)
    st.title("Algorithms & Their Explanations")
    st.markdown('<div class="page-intro"><p>This project uses complementary similarity techniques. Each method captures a different aspect of textual resemblance.</p></div>', unsafe_allow_html=True)
    with st.expander("1. Jaccard Similarity", expanded=True):
        st.write("Compares the overlap between sets of word shingles (short consecutive word sequences). It divides the size of the intersection by the size of the union.")
        st.latex(r"J(A,B)=\frac{|A\cap B|}{|A\cup B|}")
        st.caption("Useful for measuring shared word sequences while ignoring how many times each shingle occurs.")
    with st.expander("2. Cosine Similarity"):
        st.write("Represents each document using word-frequency vectors and measures the cosine of the angle between them. It focuses on the direction of the vectors rather than their length.")
        st.latex(r"\cos(\theta)=\frac{A\cdot B}{\|A\|\|B\|}")
        st.caption("Useful for comparing documents based on their term-frequency patterns.")
    with st.expander("3. Longest Common Subsequence (LCS)"):
        st.write("Uses dynamic programming to find the longest sequence of tokens that appears in both documents in the same relative order, even if the tokens are not adjacent.")
        st.caption("The implementation uses rolling rows to reduce additional memory usage. Its time complexity is O(n × m), where n and m are token counts.")
    with st.expander("4. Hybrid Similarity"):
        st.write("Combines the three base scores into one weighted score. The current implementation uses the following weights:")
        st.latex(r"H=0.40J+0.35C+0.25L")
        st.caption("J = Jaccard, C = Cosine, L = LCS. The hybrid score is intended as a combined indicator, not a legal or academic verdict.")
    with st.expander("5. N-gram / Matching Passage Detection"):
        st.write("Finds common word sequences (trigrams by default) between two documents. These shared sequences help point to potentially overlapping text.")
    with st.expander("6. Sentence-level Matching"):
        st.write("Splits documents into sentences and compares sentence pairs using SequenceMatcher. The current implementation reports pairs with a similarity ratio of at least 80%.")

elif selected_page == "How It Works":
    st.markdown('<div class="hero-kicker">Workflow guide</div>', unsafe_allow_html=True)
    st.title("How It Works")
    st.markdown('<div class="page-intro"><p>Follow these steps to compare documents and interpret the analysis.</p></div>', unsafe_allow_html=True)
    steps = [
        ("01", "Upload documents", "Choose at least two readable TXT, PDF or DOCX files."),
        ("02", "Text extraction", "The application extracts text from each uploaded document and shows a preview."),
        ("03", "Run analysis", "Start the comparison. The system evaluates every unique pair of uploaded documents."),
        ("04", "Review similarity", "Compare Jaccard, Cosine, LCS and Hybrid scores, then inspect the similarity matrix."),
        ("05", "Inspect matching text", "Expand the matching passages and sentence-level sections to review shared content."),
        ("06", "Check performance", "Review execution times and the average timing chart for the implemented techniques.")
    ]
    for number, heading, description in steps:
        st.markdown(f'<div class="info-card" style="min-height:0;margin-bottom:10px;display:flex;gap:16px;align-items:flex-start"><div style="font-family:Georgia,serif;font-size:1.5rem;color:#A48374;font-weight:700">{number}</div><div><h3 style="margin:0 0 4px">{heading}</h3><p style="margin:0">{description}</p></div></div>', unsafe_allow_html=True)
    st.warning("A high similarity score is a signal for further review, not proof of plagiarism. Consider quotations, references, common terminology and document context.")

else:
    # ==========================================
    # APPLICATION HEADER
    # ==========================================

    st.markdown('<div class="hero-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="hero-kicker">DAA Project &nbsp; / &nbsp; Document Intelligence</div>', unsafe_allow_html=True)
    st.title("Plagiarism Detection System")
    st.markdown(
        '<div class="hero-subtitle">A focused workspace to compare documents, locate overlapping passages, and evaluate textual similarity using algorithmic techniques.</div>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="hero-rule"></div></div>', unsafe_allow_html=True)


    # ==========================================
    # DOCUMENT UPLOAD
    # ==========================================

    st.markdown('<div class="section-kicker">01 · Start here</div>', unsafe_allow_html=True)
    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        "Select two or more documents",
        type=["txt", "pdf", "docx"],
        accept_multiple_files=True
    )


    # ==========================================
    # DOCUMENT PROCESSING
    # ==========================================

    if uploaded_files:

        st.write(f"**Documents uploaded:** {len(uploaded_files)}")

        if len(uploaded_files) < 2:

            st.warning("Please upload at least 2 documents.")

        else:

            documents = []
            failed_files = []

            for uploaded_file in uploaded_files:

                try:
                    extracted_text = read_document(uploaded_file)

                    if not extracted_text.strip():
                        failed_files.append(
                            (uploaded_file.name, "No readable text found.")
                        )
                        continue

                    documents.append({
                        "name": uploaded_file.name,
                        "text": extracted_text
                    })

                except Exception as error:

                    failed_files.append(
                        (uploaded_file.name, str(error))
                    )

            for filename, error in failed_files:
                st.error(f"{filename}: {error}")

            st.markdown('<div class="section-kicker">02 · Input review</div>', unsafe_allow_html=True)
            st.subheader("Document Processing Results")

            for document in documents:

                with st.expander(document["name"]):

                    st.write(
                        f"Characters extracted: {len(document['text'])}"
                    )

                    st.text(document["text"][:1000])

                    if len(document["text"]) > 1000:
                        st.caption("Showing first 1000 characters.")

            # ==========================================
            # SIMILARITY ANALYSIS
            # ==========================================

            if len(documents) >= 2:

                st.divider()

                st.markdown('<div class="section-kicker">03 · Analysis workspace</div>', unsafe_allow_html=True)
                st.subheader("Plagiarism Detection Analysis")

                if st.button(
                    "Run Similarity Analysis",
                    type="primary"
                ):

                    results = []

                    document_pairs = list(
                        combinations(documents, 2)
                    )

                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    total_pairs = len(document_pairs)

                    for index, (doc1, doc2) in enumerate(
                        document_pairs
                    ):

                        status_text.write(
                            f"Comparing {doc1['name']} with "
                            f"{doc2['name']}..."
                        )

                        text1 = doc1["text"]
                        text2 = doc2["text"]

                        # ==========================================
                        # ALGORITHM PERFORMANCE MEASUREMENT
                        # ==========================================

                        # 1. Jaccard Similarity
                        start = time.perf_counter()
                        jaccard_similarity(text1, text2)
                        jaccard_time = time.perf_counter() - start

                        # 2. Cosine Similarity
                        start = time.perf_counter()
                        cosine_similarity(text1, text2)
                        cosine_time = time.perf_counter() - start

                        # 3. LCS Similarity
                        start = time.perf_counter()
                        lcs_similarity(text1, text2)
                        lcs_time = time.perf_counter() - start

                        # 4. Hybrid Similarity
                        start = time.perf_counter()
                        scores = hybrid_similarity(text1, text2)
                        hybrid_time = time.perf_counter() - start

                        # 5. N-gram Matching
                        start = time.perf_counter()
                        passages = find_matching_passages(text1, text2)
                        passage_time = time.perf_counter() - start

                        # 6. Sentence-Level Matching
                        start = time.perf_counter()
                        sentences = find_matching_sentences(text1, text2)
                        sentence_time = time.perf_counter() - start

                        # ==========================================
                        # STORE COMPARISON RESULTS
                        # ==========================================

                        results.append({
                            "Document 1": doc1["name"],
                            "Document 2": doc2["name"],

                            "Jaccard (%)": round(
                                scores["jaccard"] * 100, 2
                            ),

                            "Cosine (%)": round(
                                scores["cosine"] * 100, 2
                            ),

                            "LCS (%)": round(
                                scores["lcs"] * 100, 2
                            ),

                            "Hybrid (%)": round(
                                scores["hybrid"] * 100, 2
                            ),

                            "Matching Passages": passages,
                            "Matching Sentences": sentences,

                            "Jaccard Time (ms)": round(
                                jaccard_time * 1000, 4
                            ),

                            "Cosine Time (ms)": round(
                                cosine_time * 1000, 4
                            ),

                            "LCS Time (ms)": round(
                                lcs_time * 1000, 4
                            ),

                            "Hybrid Time (ms)": round(
                                hybrid_time * 1000, 4
                            ),

                            "N-gram Time (ms)": round(
                                passage_time * 1000, 4
                            ),

                            "Sentence Matching Time (ms)": round(
                                sentence_time * 1000, 4
                            )
                        })

                        progress_bar.progress(
                            (index + 1) / total_pairs
                        )

                    status_text.success(
                        "Similarity analysis completed!"
                    )

                    # ==========================================
                    # RESULTS TABLE
                    # ==========================================

                    st.markdown('<div class="section-kicker">04 · Results</div>', unsafe_allow_html=True)
                    st.subheader("Comparison Results")

                    results_df = pd.DataFrame([
                        {
                            key: value
                            for key, value in result.items()
                            if key not in [
                                "Matching Passages",
                                "Matching Sentences"
                            ]
                        }
                        for result in results
                    ])

                    st.dataframe(
                        results_df,
                        width="stretch",
                        hide_index=True
                    )

                    # ==========================================
                    # SIMILARITY MATRIX
                    # ==========================================

                    st.subheader("Document Similarity Matrix")

                    document_names = [
                        document["name"] for document in documents
                    ]

                    similarity_matrix = pd.DataFrame(
                        0.0,
                        index=document_names,
                        columns=document_names
                    )

                    # Each document is 100% similar to itself
                    for name in document_names:
                        similarity_matrix.loc[name, name] = 100.0

                    # Fill matrix using Hybrid Similarity scores
                    for result in results:

                        doc1 = result["Document 1"]
                        doc2 = result["Document 2"]

                        score = result["Hybrid (%)"]

                        similarity_matrix.loc[doc1, doc2] = score
                        similarity_matrix.loc[doc2, doc1] = score

                    styled_matrix = (
                        similarity_matrix.style
                        .background_gradient(
                            cmap="Greys",
                            vmin=0,
                            vmax=100
                        )
                        .format("{:.2f}%")
                    )

                    st.dataframe(
                        styled_matrix,
                        width="stretch"
                    )

                    st.caption(
                        "The matrix displays Hybrid Similarity scores. "
                        "Higher values indicate greater textual similarity."
                    )

                    # ==========================================
                    # HIGHEST SIMILARITY
                    # ==========================================

                    highest_result = max(
                        results,
                        key=lambda item: item["Hybrid (%)"]
                    )

                    st.subheader("Highest Similarity Pair")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Document 1",
                        highest_result["Document 1"]
                    )

                    col2.metric(
                        "Document 2",
                        highest_result["Document 2"]
                    )

                    col3.metric(
                        "Hybrid Similarity",
                        f"{highest_result['Hybrid (%)']}%"
                    )

                    # ==========================================
                    # MATCHING PASSAGES
                    # ==========================================

                    st.subheader("Matching Passages")

                    for result in results:

                        with st.expander(
                            f"{result['Document 1']} vs "
                            f"{result['Document 2']} "
                            f"({result['Hybrid (%)']}%)"
                        ):

                            passages = result["Matching Passages"]

                            if passages:

                                st.write(
                                    f"**Matching sequences found:** "
                                    f"{len(passages)}"
                                )

                                for passage in passages:
                                    st.markdown(f"- `{passage}`")

                            else:

                                st.info(
                                    "No common word sequences found."
                                )

                    # ==========================================
                    # SENTENCE-LEVEL MATCHING
                    # ==========================================

                    st.subheader("Sentence-Level Matching")

                    for result in results:

                        with st.expander(
                            f"{result['Document 1']} vs "
                            f"{result['Document 2']} - "
                            f"Sentence Matches"
                        ):

                            sentences = result["Matching Sentences"]

                            if sentences:

                                st.write(
                                    f"**Matching sentence pairs found:** "
                                    f"{len(sentences)}"
                                )

                                for number, match in enumerate(
                                    sentences, start=1
                                ):

                                    st.markdown(
                                        f"**Match {number}**"
                                    )

                                    st.write(
                                        f"Document 1: "
                                        f"{match['sentence_1']}"
                                    )

                                    st.write(
                                        f"Document 2: "
                                        f"{match['sentence_2']}"
                                    )

                                    st.metric(
                                        "Sentence Similarity",
                                        f"{match['similarity']}%"
                                    )

                                    st.divider()

                            else:

                                st.info(
                                    "No similar sentences found."
                                )

                    # ==========================================
                    # PERFORMANCE ANALYSIS
                    # ==========================================

                    st.divider()

                    st.markdown('<div class="section-kicker">05 · Benchmarking</div>', unsafe_allow_html=True)
                    st.subheader("Algorithm Performance Analysis")

                    performance_data = []

                    for result in results:

                        performance_data.append({
                            "Document Pair": (
                                f"{result['Document 1']} vs "
                                f"{result['Document 2']}"
                            ),

                            "Jaccard (ms)": result["Jaccard Time (ms)"],
                            "Cosine (ms)": result["Cosine Time (ms)"],
                            "LCS (ms)": result["LCS Time (ms)"],
                            "Hybrid (ms)": result["Hybrid Time (ms)"],
                            "N-gram (ms)": result["N-gram Time (ms)"],

                            "Sentence Matching (ms)": result[
                                "Sentence Matching Time (ms)"
                            ]
                        })

                    performance_df = pd.DataFrame(performance_data)

                    st.write("Execution time for each algorithm:")

                    st.dataframe(
                        performance_df,
                        width="stretch",
                        hide_index=True
                    )

                    # ==========================================
                    # AVERAGE EXECUTION TIME
                    # ==========================================

                    st.subheader("Average Execution Time")

                    timing_columns = [
                        "Jaccard (ms)",
                        "Cosine (ms)",
                        "LCS (ms)",
                        "Hybrid (ms)",
                        "N-gram (ms)",
                        "Sentence Matching (ms)"
                    ]

                    average_times = (
                        performance_df[timing_columns].mean()
                    )

                    average_times_df = pd.DataFrame({
                        "Algorithm": average_times.index,
                        "Average Time (ms)": average_times.values
                    })

                    st.bar_chart(
                        average_times_df.set_index("Algorithm")
                    )

                    # ==========================================
                    # ANALYSIS SUMMARY
                    # ==========================================

                    st.subheader("Analysis Summary")

                    st.write(
                        f"Total documents analyzed: {len(documents)}"
                    )

                    st.write(
                        f"Total document comparisons: {total_pairs}"
                    )

                    average_similarity = sum(
                        result["Hybrid (%)"] for result in results
                    ) / len(results)

                    st.metric(
                        "Average Hybrid Similarity",
                        f"{average_similarity:.2f}%"
                    )

                    # ==========================================
                    # DOWNLOAD PDF REPORT
                    # ==========================================

                    st.divider()
                    st.markdown('<div class="section-kicker">06 · Export</div>', unsafe_allow_html=True)
                    st.subheader("Download Plagiarism Report")
                    st.write("Export the comparison scores, matching passages, sentence matches and execution-time results as a PDF.")

                    pdf_report = create_plagiarism_report(
                        documents,
                        results,
                        performance_df,
                        average_similarity
                    )

                    st.download_button(
                        label="Download Plagiarism Report (PDF)",
                        data=pdf_report,
                        file_name=f"plagiarism_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        width="stretch"
                    )

    else:

        st.info(
            "Upload at least two documents to get started."
        )
