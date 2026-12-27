import json
from pathlib import Path
import fitz
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DOCS_DIR = Path("data/docs")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

TENDERS = [
    {"file": "nit_cpwd_delhi.pdf", "scan": False, "dept": "Central Public Works Department (CPWD), New Delhi", "id": "CPWD/EE/DEL-IV/2026-27/104", "work": "Smart LED Street Lighting Upgrade — Sector 12", "est": "Rs. 48,50,000", "emd": "Rs. 97,000", "deadline": "25-01-2027", "fee": "Rs. 1,500", "completion": "6 Months", "eligibility": "Class-II CPWD Electrical Contractor"},
    {"file": "nit_uppwd_noida.pdf", "scan": False, "dept": "Uttar Pradesh Public Works Department (UPPWD), Noida", "id": "UPPWD/NOIDA/CD-2/2026/882", "work": "Bituminous Road Resurfacing — Sector 62 Ring Road", "est": "Rs. 2,50,00,000", "emd": "Rs. 5,00,000", "deadline": "10-02-2027", "fee": "Rs. 5,000", "completion": "9 Months", "eligibility": "Minimum annual turnover Rs. 1.5 Crore"},
    {"file": "nit_railways_wr.pdf", "scan": False, "dept": "Western Railway, Divisional Office Mumbai Central", "id": "WR/BCT/ENG/2026/319", "work": "Platform Shelter Fabrication at Borivali Station", "est": "Rs. 1,10,00,000", "emd": "Rs. 2,20,000", "deadline": "30-11-2026", "fee": "Rs. 3,000", "completion": "8 Months", "eligibility": "RDSO approved steel fabricator"},
    {"file": "nit_smartcity_indore.pdf", "scan": False, "dept": "Indore Smart City Development Ltd. (ISCDL)", "id": "ISCDL/IT/2026-27/071", "work": "CCTV Traffic Analytics Command Center Expansion", "est": "Rs. 6,40,00,000", "emd": "Rs. 12,80,000", "deadline": "20-02-2027", "fee": "Rs. 10,000", "completion": "12 Months", "eligibility": "ISO 27001 certified System Integrator"},
    {"file": "nit_wbhd_scan.pdf", "scan": True, "dept": "West Bengal Housing Directorate, Kolkata", "id": "WBHD/EE/ED-1/eNIT-19/2026-27", "work": "Electrical Rewiring of Block C Staff Quarters", "est": "Rs. 5,20,000", "emd": "Rs. 10,400", "deadline": "18-01-2027", "fee": "Rs. 750", "completion": "45 Days", "eligibility": "Valid WB Electrical Supervisor License"},
    {"file": "nit_aiims_scan.pdf", "scan": True, "dept": "AIIMS Bhopal — Procurement Cell", "id": "AIIMS/BPL/MED/2026/554", "work": "Supply of Portable Ultrasound Diagnostics Units", "est": "Rs. 1,85,00,000", "emd": "Rs. 3,70,000", "deadline": "05-03-2027", "fee": "Rs. 2,500", "completion": "60 Days", "eligibility": "OEM or Authorized Indian Distributor"},
]

styles = getSampleStyleSheet()
for t in TENDERS:
    raw_path = DOCS_DIR / ("_tmp_" + t["file"] if t["scan"] else t["file"])
    final_path = DOCS_DIR / t["file"]
    doc = SimpleDocTemplate(str(raw_path), pagesize=A4)
    story = [
        Paragraph("<b>NOTICE INVITING e-TENDER (NIT)</b>", styles["Title"]),
        Paragraph(f"<b>Issuing Authority:</b> {t['dept']}", styles["Heading3"]),
        Spacer(1, 10),
        Paragraph(f"Online percentage-rate bids are invited for: <b>{t['work']}</b>. All bids must be submitted before the closing date.", styles["BodyText"]),
        Spacer(1, 12),
    ]
    tbl = Table([
        ["Parameter", "Details"],
        ["Tender Reference ID", t["id"]],
        ["Estimated Cost Put to Tender", t["est"]],
        ["Earnest Money Deposit (EMD)", t["emd"]],
        ["Bid Submission Deadline", t["deadline"]],
        ["Tender Processing Fee", t["fee"]],
        ["Completion Period", t["completion"]],
        ["Key Eligibility Criterion", t["eligibility"]],
    ], colWidths=[180, 290])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(tbl)
    doc.build(story)
    if t["scan"]:
        src = fitz.open(raw_path)
        pix = src[0].get_pixmap(dpi=150)
        img_path = DOCS_DIR / "_tmp_scan.jpg"
        Image.frombytes("RGB", [pix.width, pix.height], pix.samples).rotate(0.8, expand=True, fillcolor="white").save(img_path, quality=75)
        out = fitz.open()
        pg = out.new_page(width=A4[0], height=A4[1])
        pg.insert_image(pg.rect, filename=str(img_path))
        out.save(final_path)
        src.close(); out.close(); raw_path.unlink(); img_path.unlink()

QA_EVAL = [
    {"id": "Q01", "cat": "table", "question": "What is the EMD amount for the CPWD Sector 12 Street Lighting tender?", "doc_id": "nit_cpwd_delhi.pdf", "page_num": 1, "expected_keywords": ["97,000"], "unanswerable": False},
    {"id": "Q02", "cat": "id", "question": "What is the exact Tender Reference ID for the UPPWD Noida road resurfacing tender?", "doc_id": "nit_uppwd_noida.pdf", "page_num": 1, "expected_keywords": ["UPPWD/NOIDA/CD-2/2026/882"], "unanswerable": False},
    {"id": "Q03", "cat": "table", "question": "What is the bid submission deadline for the Western Railway Borivali Platform Shelter tender?", "doc_id": "nit_railways_wr.pdf", "page_num": 1, "expected_keywords": ["30-11-2026"], "unanswerable": False},
    {"id": "Q04", "cat": "table", "question": "Which ISO certification is required for the Indore Smart City CCTV tender?", "doc_id": "nit_smartcity_indore.pdf", "page_num": 1, "expected_keywords": ["27001"], "unanswerable": False},
    {"id": "Q05", "cat": "table", "question": "What is the estimated cost put to tender for UPPWD Noida road resurfacing?", "doc_id": "nit_uppwd_noida.pdf", "page_num": 1, "expected_keywords": ["2,50,00,000"], "unanswerable": False},
    {"id": "Q06", "cat": "table", "question": "What is the tender processing fee for Indore Smart City CCTV expansion?", "doc_id": "nit_smartcity_indore.pdf", "page_num": 1, "expected_keywords": ["10,000"], "unanswerable": False},
    {"id": "Q07", "cat": "table", "question": "What is the completion period for the CPWD New Delhi street lighting work?", "doc_id": "nit_cpwd_delhi.pdf", "page_num": 1, "expected_keywords": ["6"], "unanswerable": False},
    {"id": "Q08", "cat": "table", "question": "What is the EMD amount for Western Railway tender WR/BCT/ENG/2026/319?", "doc_id": "nit_railways_wr.pdf", "page_num": 1, "expected_keywords": ["2,20,000"], "unanswerable": False},
    {"id": "Q09", "cat": "table", "question": "What is the minimum annual turnover required in nit_uppwd_noida.pdf?", "doc_id": "nit_uppwd_noida.pdf", "page_num": 1, "expected_keywords": ["1.5"], "unanswerable": False},
    {"id": "Q10", "cat": "id", "question": "What is the Tender Reference ID of the Indore Smart City CCTV project?", "doc_id": "nit_smartcity_indore.pdf", "page_num": 1, "expected_keywords": ["ISCDL/IT/2026-27/071"], "unanswerable": False},
    {"id": "Q11", "cat": "scanned", "question": "What is the EMD amount for the West Bengal Housing Directorate electrical rewiring tender?", "doc_id": "nit_wbhd_scan.pdf", "page_num": 1, "expected_keywords": ["10,400"], "unanswerable": False},
    {"id": "Q12", "cat": "scanned", "question": "What is the completion period for the West Bengal Housing Directorate staff quarters rewiring?", "doc_id": "nit_wbhd_scan.pdf", "page_num": 1, "expected_keywords": ["45"], "unanswerable": False},
    {"id": "Q13", "cat": "scanned", "question": "What is the Tender Reference ID for the AIIMS Bhopal ultrasound tender?", "doc_id": "nit_aiims_scan.pdf", "page_num": 1, "expected_keywords": ["AIIMS/BPL/MED/2026/554"], "unanswerable": False},
    {"id": "Q14", "cat": "scanned", "question": "What is the bid submission deadline for AIIMS Bhopal portable ultrasound units?", "doc_id": "nit_aiims_scan.pdf", "page_num": 1, "expected_keywords": ["05-03-2027"], "unanswerable": False},
    {"id": "Q15", "cat": "scanned", "question": "What is the estimated cost of the AIIMS Bhopal portable ultrasound tender?", "doc_id": "nit_aiims_scan.pdf", "page_num": 1, "expected_keywords": ["1,85,00,000"], "unanswerable": False},
    {"id": "Q16", "cat": "unanswerable", "question": "What is the liquidated damages penalty percentage per week in the CPWD Sector 12 tender?", "doc_id": None, "page_num": None, "expected_keywords": [], "unanswerable": True},
    {"id": "Q17", "cat": "unanswerable", "question": "What is the bank IFSC code for submitting EMD in the AIIMS Bhopal tender?", "doc_id": None, "page_num": None, "expected_keywords": [], "unanswerable": True},
    {"id": "Q18", "cat": "unanswerable", "question": "Who is the Chief Engineer's contact phone number for the UPPWD Noida tender?", "doc_id": None, "page_num": None, "expected_keywords": [], "unanswerable": True},
    {"id": "Q19", "cat": "unanswerable", "question": "What is the GST percentage applicable to the Western Railway Borivali shelter tender?", "doc_id": None, "page_num": None, "expected_keywords": [], "unanswerable": True},
    {"id": "Q20", "cat": "unanswerable", "question": "Does the Indore Smart City CCTV tender mention a pre-bid meeting venue address?", "doc_id": None, "page_num": None, "expected_keywords": [], "unanswerable": True},
]
Path("data/qa_eval.json").write_text(json.dumps(QA_EVAL, indent=2))
print("Dataset built: 6 PDFs (2 scanned) + 20 Q&A pairs.")
