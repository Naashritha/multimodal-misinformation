import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn
from pathlib import Path

def create_element(name):
    return OxmlElement(name)

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_table_borders(table, color="D3D3D3"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="none"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

def build_report():
    doc = docx.Document()

    # Set Margins: Normal (1 inch all sides)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.0)

    # Base Normal Style
    style_normal = doc.styles['Normal']
    font = style_normal.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    font.color.rgb = RGBColor(0, 0, 0)
    style_normal.paragraph_format.line_spacing = 1.5
    style_normal.paragraph_format.space_after = Pt(6)

    def add_title(text, size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(text)
        run.bold = bold
        run.font.name = 'Times New Roman'
        run.font.size = Pt(size)
        return p

    def add_heading_1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(14)
        return p

    def add_heading_2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12.5)
        return p

    def add_heading_3(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        return p

    def add_body(text, space_after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.5
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        return p

    def add_bullet(bold_prefix, text):
        p = doc.add_paragraph(style='List Bullet')
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.3
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.name = 'Times New Roman'
        r_pre.font.size = Pt(12)
        r_txt = p.add_run(text)
        r_txt.font.name = 'Times New Roman'
        r_txt.font.size = Pt(12)
        return p

    def add_caption(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(12)
        run = p.add_run(text)
        run.italic = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(10.5)
        return p

    # =========================================================================
    # 1. TITLE PAGE
    # =========================================================================
    add_title("MULTIMODAL MISINFORMATION DETECTION ON SOCIAL MEDIA USING AI", size=18, bold=True, space_after=18)
    add_title("A PROJECT REPORT SUBMITTED IN PARTIAL FULFILLMENT OF THE\nREQUIREMENTS FOR THE AWARD OF THE DEGREE OF", size=12, bold=False, space_after=14)
    add_title("BACHELOR OF TECHNOLOGY\nIN\nCOMPUTER SCIENCE AND ENGINEERING – DATA SCIENCE", size=14, bold=True, space_after=20)
    
    add_title("SUBMITTED BY:", size=12, bold=True, space_after=6)
    add_title("K. VARSHITH                (23071A67F7)\nM. KOUSTHUB               (23071A67F8)\nM. RAJASHEKAR             (23071A67G3)\nN. NAASHRITHA            (23071A67G4)", size=12, bold=False, space_after=24)

    add_title("UNDER THE GUIDANCE OF", size=12, bold=True, space_after=6)
    add_title("Dr. K. Srinivas\nSr. Assistant Professor\nDept. of CSE – (CyS, DS) and AI&DS", size=13, bold=True, space_after=30)

    add_title("DEPARTMENT OF CSE – (CyS, DS) and AI&DS\nVALLURUPALLI NAGESWARA RAO VIGNANA JYOTHI\nINSTITUTE OF ENGINEERING & TECHNOLOGY\n(An Autonomous Institute, Accredited by NAAC with 'A++' Grade, NBA Accredited)\nVignana Jyothi Nagar, Bachupally, Hyderabad – 500090, Telangana, India", size=12, bold=True, space_after=12)
    add_title("NOVEMBER 2026", size=13, bold=True, space_after=0)
    doc.add_page_break()

    # =========================================================================
    # 2. CERTIFICATES & DECLARATIONS
    # =========================================================================
    add_title("DEPARTMENT OF CSE – (CyS, DS) and AI&DS\nVNR VIGNANA JYOTHI INSTITUTE OF ENGINEERING & TECHNOLOGY", size=14, bold=True, space_after=6)
    add_title("CERTIFICATE", size=16, bold=True, space_after=18)
    
    add_body(
        "This is to certify that the Major Project Phase–I report titled “MULTIMODAL MISINFORMATION DETECTION ON SOCIAL MEDIA USING AI” "
        "is a record of bona fide work submitted by K. VARSHITH (23071A67F7), M. KOUSTHUB (23071A67F8), M. RAJASHEKAR (23071A67G3), and N. NAASHRITHA (23071A67G4) "
        "in partial fulfillment of the requirements for the award of the degree of Bachelor of Technology in Computer Science and Engineering – Data Science of "
        "Jawaharlal Nehru Technological University Hyderabad (JNTUH), under VNRVJIET B.Tech. R22 Academic Regulations. The work has been carried out under our guidance "
        "and supervision at Vallurupalli Nageswara Rao Vignana Jyothi Institute of Engineering & Technology, Hyderabad."
    )
    add_body(
        "The report is original, free from plagiarism, and complies with Institute guidelines, including those related to academic ethics and AI-generated content."
    )

    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(36)
    p_sig.paragraph_format.space_after = Pt(24)
    run_sig1 = p_sig.add_run("Signature of Supervisor                                                               Signature of HOD\n")
    run_sig1.bold = True
    p_sig.add_run("Dr. K. Srinivas                                                                           Dr. P.V. Siva Kumar\n")
    p_sig.add_run("Sr. Assistant Professor                                                              Associate Professor & HOD\n")
    p_sig.add_run("Dept. of CSE – (CyS, DS) and AI&DS                                       Dept. of CSE – (CyS, DS) and AI&DS\n")
    p_sig.add_run("VNR VJIET, Hyderabad                                                                VNR VJIET, Hyderabad\n")
    doc.add_page_break()

    # Plagiarism & Approval Certificate
    add_title("APPROVAL CERTIFICATE", size=16, bold=True, space_after=18)
    add_body(
        "The Major Project Phase–I evaluation for the project titled “MULTIMODAL MISINFORMATION DETECTION ON SOCIAL MEDIA USING AI,” submitted by "
        "Mr. K. Varshith (23071A67F7), Ms. M. Kousthub (23071A67F8), Mr. M. Rajashekar (23071A67G3), and Ms. N. Naashritha (23071A67G4), "
        "was conducted on __________________. The project has been evaluated in accordance with the applicable requirements of the VNRVJIET B.Tech. R22 Academic Regulations "
        "for the Bachelor of Technology programme in Computer Science and Engineering – Data Science."
    )

    p_eval = doc.add_paragraph()
    p_eval.paragraph_format.space_before = Pt(48)
    p_eval.paragraph_format.space_after = Pt(48)
    run_eval = p_eval.add_run("INTERNAL EXAMINER                                                                     EXTERNAL EXAMINER\n")
    run_eval.bold = True

    # Declaration
    add_title("DECLARATION", size=16, bold=True, space_after=18)
    add_body(
        "We, the undersigned, declare that the Major Project Phase–I titled “MULTIMODAL MISINFORMATION DETECTION ON SOCIAL MEDIA USING AI” has been carried out by us "
        "in partial fulfillment of the requirements for the award of the degree of Bachelor of Technology in Computer Science and Engineering – Data Science of "
        "Jawaharlal Nehru Technological University Hyderabad (JNTUH), under VNRVJIET B.Tech. R22 Academic Regulations, at Vallurupalli Nageswara Rao Vignana Jyothi "
        "Institute of Engineering & Technology, Hyderabad."
    )
    add_body(
        "We further declare that this work is original, has not been submitted previously for any degree or diploma, and complies with the Institute’s academic ethics "
        "and plagiarism guidelines. The individual contributions of all team members are clearly indicated in Appendix A of this report."
    )
    
    p_dec = doc.add_paragraph()
    p_dec.paragraph_format.space_before = Pt(24)
    p_dec.add_run("PLACE: HYDERABAD\nDATE: __________________\n\n").bold = True
    p_dec.add_run("Signatures of the Students:\n1. K. VARSHITH (23071A67F7)\n2. M. KOUSTHUB (23071A67F8)\n3. M. RAJASHEKAR (23071A67G3)\n4. N. NAASHRITHA (23071A67G4)\n")
    doc.add_page_break()

    # =========================================================================
    # 3. ABSTRACT
    # =========================================================================
    add_title("ABSTRACT", size=16, bold=True, space_after=14)
    add_body(
        "The exponential proliferation of decentralized social media platforms has transformed digital content into a primary conduit for news dissemination. "
        "However, it has concurrently accelerated the viral spread of multimodal misinformation comprising deceptive text, manipulated imagery, and synthetic video. "
        "Existing misinformation detection frameworks predominantly focus on isolated modalities or deploy basic early fusion techniques, leaving them unable to capture "
        "complex cross-modal discrepancies where authentic, unmanipulated visual assets are maliciously repurposed with deceptive captions (commonly termed 'out-of-context' "
        "or 'cheap fakes'). Furthermore, conventional machine learning models lack grounding in real-time authoritative web evidence."
    )
    add_body(
        "To address these limitations, this project presents an explainable, agent-orchestrated Multimodal Misinformation Detection Framework that unifies three "
        "complementary analytical pillars: (i) General Multimodal Misinformation Detection, (ii) Out-of-Context (OOC) Media Detection, and (iii) Evidence-Based Fact Verification. "
        "The framework extracts dense textual representations using all-MiniLM-L6-v2 (384-d), visual representations using CLIP ViT-B/32 (512-d), and computes cross-modal "
        "cosine consistency to assemble an 897-dimensional fusion vector for neural classification. For out-of-context detection, a 2,049-dimensional interaction vector is "
        "engineered by incorporating element-wise absolute difference (|T - I|), Hadamard multiplication (T ⊙ I), and angular similarity. To verify factual claims, an autonomous "
        "agent built on the Google Agent Development Kit (ADK) extracts atomic claims, executes domain-filtered neural web searches via the Tavily API, and evaluates evidence using "
        "the Gemini LLM to render calibrated SUPPORTED, REFUTED, or UNCERTAIN verdicts."
    )
    add_body(
        "In Phase–I experimental evaluations, the general multimodal classifier achieved 89.34% accuracy and 89.64% F1-score on a balanced subset of the Fakeddit benchmark "
        "(18,606 samples), significantly outperforming unimodal baselines. The out-of-context classifier achieved 70.29% accuracy and 68.03% F1-score on the NewsCLIPpings benchmark "
        "(85,360 samples), matching published competitive baselines for frozen vision-language encoders. The fact-verification engine was benchmarked on 66 gold claims from the "
        "FEVER dataset, achieving 84.85% accuracy and 98.53% macro-precision, while proving that UNCERTAIN verdicts act as a vital safety filter against automated hallucinations. "
        "A working full-stack prototype featuring a FastAPI backend and a React dashboard was successfully deployed. Phase–II will extend the system to video stream decomposition, "
        "contextual memory indexing, and adaptive trust fusion."
    )
    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.space_before = Pt(8)
    r_kw = p_kw.add_run("Keywords: ")
    r_kw.bold = True
    p_kw.add_run("Multimodal Misinformation Detection, Out-of-Context Detection, Fact Verification, Google ADK, CLIP, MiniLM, Evidence Retrieval, Explainable AI.")
    doc.add_page_break()

    # =========================================================================
    # 4. ACKNOWLEDGEMENT & PRELIMINARY LISTS
    # =========================================================================
    add_title("ACKNOWLEDGEMENT", size=16, bold=True, space_after=14)
    add_body(
        "We express our deep sense of gratitude to our beloved President, Sri. D. Suresh Babu, VNR Vignana Jyothi Institute of Engineering & Technology, "
        "for permitting us to carry out this project. With immense pleasure, we record our deep sense of gratitude to our beloved Principal, Dr. B. Chennakesava Rao, "
        "for his constant encouragement and institutional support."
    )
    add_body(
        "We express our sincere thanks to Dr. P.V. Siva Kumar, Associate Professor & Head of the Department, Department of CSE – (CyS, DS) and AI&DS, "
        "for his valuable guidance, encouragement, and infrastructural facilities provided to carry out our work."
    )
    add_body(
        "We take immense pleasure in expressing our deep sense of gratitude to our project guide, Dr. K. Srinivas, Senior Assistant Professor, "
        "Department of CSE – (CyS, DS) and AI&DS, for his invaluable technical suggestions, continuous guidance, and rare research insights throughout Phase–I of this project."
    )
    add_body(
        "Finally, we extend our sincere gratitude to all faculty members, technical staff, and our peers for their direct and indirect support in the successful completion of Phase–I."
    )
    
    p_ack_names = doc.add_paragraph()
    p_ack_names.paragraph_format.space_before = Pt(18)
    p_ack_names.add_run(
        "K. VARSHITH (23071A67F7)\n"
        "M. KOUSTHUB (23071A67F8)\n"
        "M. RAJASHEKAR (23071A67G3)\n"
        "N. NAASHRITHA (23071A67G4)\n"
    ).bold = True
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1 - INTRODUCTION
    # =========================================================================
    add_title("CHAPTER 1\nINTRODUCTION", size=16, bold=True, space_after=18)
    
    add_heading_1("1.1 Background of the Problem")
    add_body(
        "The rapid growth of social media and decentralized online communication platforms has established digital content as a primary vehicle for news dissemination "
        "and public discourse. Users across the globe can author, distribute, and consume multimedia content containing text, images, and video in real time. While this "
        "democratization of media accelerates access to breaking news, it concurrently acts as an unvetted conduit for the viral spread of digital misinformation."
    )
    add_body(
        "Misinformation manifests across diverse, sophisticated modalities. Fabricated narratives often pair sensational claims with doctored images or synthetically "
        "manipulated media. Even more deceptively, authentic visual assets are frequently repurposed in an out-of-context manner ('cheap fakes'), where an unedited image is "
        "paired with a false caption or misattributed to a different time, location, or event. With the emergence of high-fidelity generative artificial intelligence and diffusion models, "
        "the boundary between factual truth and synthetic deception has blurred, creating significant challenges for traditional digital forensics and manual content moderation."
    )

    add_heading_1("1.2 Need and Relevance")
    add_body(
        "Single-modality misinformation detectors evaluate textual statements or visual assets in isolation. This paradigm suffers from critical failure modes. An image "
        "examined independently may depict an authentic, unaltered crowd gathering, revealing zero digital manipulation. Text evaluated independently may describe a historical "
        "riot. However, when the authentic gathering photograph is paired with the riot headline to falsely claim a violent protest is currently occurring, the resulting multimodal "
        "association becomes deceptive."
    )
    add_body(
        "Furthermore, high cross-modal similarity does not guarantee factual truth; a caption that accurately describes what is depicted in an image may still present a completely "
        "fabricated factual claim. Consequently, there is an urgent technical need for an integrated framework capable of: (i) analyzing text and imagery jointly, (ii) capturing subtle "
        "out-of-context mismatches, (iii) verifying claims against real-time authoritative web evidence, (iv) dynamically routing multimodal execution via autonomous agents, and "
        "(v) providing transparent, explainable predictions that separate statistical classification from evidence-grounded verification."
    )

    add_heading_1("1.3 Problem Statement")
    add_body(
        "Given a digital social media post P = (T, I) consisting of an arbitrary textual string T and an associated visual image I, the objective is to build an automated artificial "
        "intelligence system that: (i) classifies whether the post constitutes general misinformation (Y_misinfo ∈ {Misinformation, Non-Misinformation}), (ii) determines whether "
        "the photographic asset is contextually congruent with the caption or repurposed out-of-context (Y_OOC ∈ {In-Context, Out-of-Context}), and (iii) identifies verifiable factual "
        "claims embedded within T (or extracted from I via optical character recognition) and renders an evidence-grounded verification verdict V ∈ {SUPPORTED, REFUTED, UNCERTAIN} "
        "substantiated by credible, dynamically retrieved external evidence."
    )

    add_heading_1("1.4 Aim and Objectives")
    add_body(
        "Aim: To design, implement, and evaluate an explainable, agent-orchestrated multimodal misinformation detection system that integrates cross-modal feature interactions "
        "with real-time evidence retrieval to detect fabricated, out-of-context, and factually erroneous social media content."
    )
    add_body("The specific objectives of the project are:")
    add_bullet("1. Multimodal Text and Image Misinformation Detection: ", "Extract dense semantic representations from text (MiniLM) and imagery (CLIP), model cross-modal semantic consistency, and classify content using supervised neural fusion.")
    add_bullet("2. Out-of-Context Misinformation Detection: ", "Engineer explicit cross-modal interaction representations (element-wise difference, Hadamard product, and cosine similarity) to identify when genuine visual assets are paired with misleading captions.")
    add_bullet("3. Evidence-Based Fact Verification: ", "Parse atomic factual claims from multimodal content, retrieve authoritative external evidence via neural web search, and verify claims using evidence-grounded reasoning (Gemini LLM) into SUPPORTED, REFUTED, or UNCERTAIN verdicts.")
    add_bullet("4. Video Misinformation Detection (Phase–II): ", "Extend the architecture to dynamic media by decomposing video streams into keyframes and audio transcriptions to identify temporal and multimodal manipulations.")
    add_bullet("5. Autonomous Orchestration & Explainable UI: ", "Coordinate the decoupled detection pipelines via Google Agent Development Kit (ADK) and deliver an interactive dashboard presenting separate, interpretable prediction metrics.")

    add_heading_1("1.5 Scope of Work")
    add_body(
        "The scope of this project encompasses the design, algorithmic implementation, and empirical evaluation of a multimodal misinformation detection platform. "
        "During Phase–I, the scope focuses on text-image multimodal misinformation detection (evaluated on the Fakeddit benchmark, 18,606 samples) and out-of-context detection "
        "(evaluated on the NewsCLIPpings benchmark, 85,360 samples), alongside an ADK-driven fact-verification proof of concept evaluated on the FEVER benchmark. "
        "Extending the platform to continuous, real-time ingestion of live social media streams and full video stream decomposition constitutes the planned scope for Phase–II."
    )

    add_heading_1("1.6 Engineering, Environmental, Societal, and Cost Considerations")
    add_bullet("Engineering Considerations: ", "The system enforces strict modularity and standard API contracts. Preprocessing, feature extraction, classifier inference, and agentic retrieval operate as independent services, ensuring extensibility without requiring full pipeline re-architecting.")
    add_bullet("Environmental & Computational Considerations: ", "Rather than fine-tuning monolithic, multi-billion parameter vision-language models end-to-end—which incurs substantial energy consumption and carbon emissions—the design relies on frozen, lightweight pretrained encoders coupled with compact Multi-Layer Perceptrons. This ensures efficient training and inference on standard commodity hardware.")
    add_bullet("Societal Impact: ", "By providing transparent evidence links and distinguishing between statistical mismatch and factual refutation, the framework mitigates automated censorship risks while aiding human moderators in combating coordinated disinformation campaigns.")
    add_bullet("Cost Considerations: ", "Utilizing open-source representation backbones paired with selective, on-demand external API queries ensures operational cost efficiency compared to running continuous, high-latency cloud LLM inference.")

    add_heading_1("1.7 Organization of the Report")
    add_body(
        "The report is organized into five structured chapters: Chapter 1 presents the problem background, motivation, aim, objectives, and scope. Chapter 2 provides an exhaustive "
        "literature review of twenty contemporary works, critical analysis, and identified research gaps. Chapter 3 details the proposed system architecture, mathematical formulations, "
        "and Google ADK orchestration. Chapter 4 documents Phase–I experimental outcomes, dataset distributions, benchmark comparisons, and error analyses. Chapter 5 outlines expected "
        "outcomes, milestone schedules, Phase–II extensions, and Phase–I conclusions."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 2 - LITERATURE REVIEW
    # =========================================================================
    add_title("CHAPTER 2\nLITERATURE REVIEW", size=16, bold=True, space_after=18)
    add_heading_1("2.1 Overview of Existing Work")
    add_body(
        "Multimodal misinformation detection has gained significant attention because modern deceptive content is increasingly distributed as combined text, image, and video "
        "narratives. Early studies demonstrated that unimodal textual analysis fails when visual content contradicts narrative claims or when authentic imagery is repurposed in misleading "
        "contexts. Subsequent research introduced cross-modal contrastive alignment, out-of-context benchmark datasets (e.g., NewsCLIPpings, VisualNews), and retrieval-augmented "
        "fact-checking pipelines."
    )

    add_heading_1("2.2 Comparison of Methods / Approaches")
    add_body("Table 2.1 presents a comprehensive comparative summary of twenty key research works covering multimodal classification, out-of-context analysis, forensic vision, and evidence retrieval.")

    # Table 2.1
    t_lit = doc.add_table(rows=1, cols=6)
    t_lit.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_lit)
    headers = ["#", "Author & Year", "Title / Venue", "Proposed Method", "Dataset(s)", "Key Limitations"]
    hdr_cells = t_lit.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        hdr_cells[i].paragraphs[0].runs[0].bold = True
        set_cell_background(hdr_cells[i], "EAEAEA")
        set_cell_margins(hdr_cells[i], top=80, bottom=80, left=100, right=100)

    papers_data = [
        ("1", "H. Liu et al. (2024)", "Robust Domain Misinformation Detection via Multi-Modal Feature Alignment (IEEE TIFS)", "RDCM framework with inter-domain alignment to reduce domain shift.", "PHEME, Twitter", "Sensitive to kernel choices; high computation on high-dimensional vectors."),
        ("2", "P. Qi et al. (2024)", "SNIFFER: Multimodal Large Language Model for Explainable OOC Detection (CVPR)", "Two-stage instruction tuning on InstructBLIP incorporating external evidence.", "NewsCLIPpings", "External retrieval introduces noise; fails when evidence is absent."),
        ("3", "G. P. Delvecchio et al. (2025)", "Zero-Shot Warning Generation for Misinformative Multimodal Content (WACVW)", "Web-based evidence retrieval via inverse image search with zero-shot prompting.", "NewsCLIPpings (Merged)", "Heavy reliance on search engine ranking; susceptible to conflicting web evidence."),
        ("4", "Y. Li et al. (2025)", "Unleashing the Potential of Consistency Learning for Media Manipulation (CVPR)", "Contextual-Semantic Consistency Learning (CSCL) with separate visual/textual branches.", "DGM4 (230k pairs)", "Evaluated primarily on DGM4; restricted to four predefined manipulation primitives."),
        ("5", "D. Walker et al. (2024)", "Generalising Across Domains in Video Misinformation Detection (IST-Africa)", "Domain-specific pretraining with specialized model streams per misinformation category.", "YouTube-Audit (2,672 entries)", "Limited to five specific conspiracy domains; constrained samples per class."),
        ("6", "Y. Zhang et al. (2026)", "VMD-FACT: A New Video Dataset & MLLM Method for Realistic AI Videos (CVPR)", "Multi-agent framework generating realistic claim-video pairs and benchmark RAVM.", "RAVM (9,049 pairs)", "High computational overhead; cannot anticipate future generative architectures."),
        ("7", "Y. Cai et al. (2025)", "DeepShield: Fortifying Deepfake Video Detection with Local/Global Forgery (ICCV)", "Local-to-global forgery detection using Local Patch Guidance (LPG).", "FaceForensics++, Celeb-DF", "Performance degrades significantly against unseen generative facial synthesis."),
        ("8", "Z. Zhou et al. (2025)", "AIGI-Holmes: Explainable AI-Generated Image Detection via MLLMs (ICCV)", "MLLM framework augmenting LLaVA with a low-level visual noise print expert.", "Holmes-SFTSet (65K)", "MLLMs have limited intrinsic low-level sensory bandwidth; costly dataset."),
        ("9", "K. Sun et al. (2025)", "Towards General Visual-Linguistic Face Forgery Detection (CVPR)", "Face Forgery Text Generator (FFTG) generating fine-grained manipulation masks.", "FaceForensics++, DFDC", "MLLM hallucination risk; depends strictly on paired authentic/manipulated source images."),
        ("10", "Z. Chrysidis et al. (2026)", "The Synthetic Media Shift: Tracking Rise, Virality & Detectability (CVPRW)", "Systematic taxonomy and tracking framework applied to X Community Notes.", "CONVEX (152k notes)", "Relies on crowd-sourced weak labels; vulnerable to platform access constraints."),
        ("11", "S.-I. Papadopoulos et al. (2025)", "RED-DOT: Multimodal Fact-Checking via Relevant Evidence Detection (IEEE TCSS)", "Directed Transformer (RED-DOT) identifying whether evidence supports or refutes.", "NewsCLIPpings+, VERITE", "Training set limited to ~85k samples; targets repurposing rather than full text falsification."),
        ("12", "A. U. Dey et al. (2025)", "Fact-Checking with Contextual Narratives: Leveraging RAG LLMs (IEEE TCSS)", "CRAVE framework combining cluster-based text/image retrieval with LLM reasoning.", "VERITE, NewsCLIPpings", "External commercial search APIs introduce geographic, temporal, and political bias."),
        ("13", "S. Duwal et al. (2025)", "Evidence-Grounded Multimodal Detection with Attention-Based GNNs (CVPRW)", "Graph Neural Network (EGMMG) modeling relational dependencies between claims and snippets.", "Factify (14k balanced)", "Visual inputs are primarily used as query keys for search rather than intrinsic forensic analysis."),
        ("14", "A. Girón et al. (2026)", "Discourse-Driven Detection of Multimodal Misinformation (IEEE TETCI)", "LANTERN: converts social media discussion trees into graph-structured prompts for LVLMs.", "Fakeddit, Twitter15", "Performance deteriorates beyond 5 replies; early detection impossible before comments accrue."),
        ("15", "D. Xu et al. (2025)", "RW-Post: Auditable Evidence-Grounded Multimodal Fact-Checking (CVPRW)", "Post-aligned benchmark linking social posts with Snopes fact-checks and explicit reasoning.", "RW-Post (1,520 posts)", "Large Vision-Language Models still hallucinate evidence links when search results are sparse."),
        ("16", "S.-I. Papadopoulos et al. (2025)", "Similarity over Factuality: Are We Making Progress on Multimodal OOC? (WACV)", "MUSE framework quantifying similarity shortcuts between claims, images, and external evidence.", "NewsCLIPpings, VERITE", "Proves that high performance on NewsCLIPpings often relies on superficial similarity shortcuts."),
        ("17", "T. Li et al. (2026)", "Omni-Fake: Benchmarking Unified Multimodal Social Media Deepfakes (CVPR)", "Unified benchmark evaluating image, audio, video, and talking-head manipulations.", "Omni-Fake-Set (OOD)", "Severe accuracy degradation on held-out out-of-distribution generators and partial edits."),
        ("18", "A. Bhattacharya et al. (2025)", "Can Out-of-Domain Data Help Learn Domain-Specific Prompts? (WACV)", "DPOD: Domain-specific prompt tuning using out-of-domain regularization and alignment loss.", "NewsCLIPpings, VERITE", "Struggles when captions describe multiple disparate visual entities simultaneously."),
        ("19", "G. Singh et al. (2026)", "Tracing Online Misinformation Sources: A Systematic Review (CVPRW)", "Comprehensive survey analyzing multimodal misinformation provenance and diffusion cascades.", "Diffusion cascades", "Highlights that current detection tools are fragmented and lack unified source localization."),
        ("20", "Devank et al. (2024)", "CoVLM: Leveraging Consensus from Vision-Language Models (ACCV)", "Semi-supervised consensus learning using pseudo-labels generated by ensemble VLMs.", "NewsCLIPpings, GossipCop", "Relies heavily on the unverified pseudo-label distribution generated by teacher models.")
    ]

    for p in papers_data:
        row = t_lit.add_row()
        for idx, val in enumerate(p):
            cell = row.cells[idx]
            cell.text = val
            cell.paragraphs[0].paragraph_format.line_spacing = 1.15
            cell.paragraphs[0].paragraph_format.space_after = Pt(2)
            cell.paragraphs[0].runs[0].font.size = Pt(9.5)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)

    add_caption("Table 2.1: Comprehensive comparative literature survey of contemporary approaches.")

    add_heading_1("2.3 Critical Analysis of Literature and Inferences")
    add_body(
        "A critical analysis of the literature reveals three fundamental insights: (1) The Similarity vs. Factuality Paradox: High semantic cosine similarity between text and images "
        "does not establish factual truth, as propaganda frequently pairs authentic photos with deceptive text that shares high conceptual overlap. (2) Fragility of Monolithic Classifiers: "
        "Models trained on static benchmark splits overfit to specific platform artifacts and struggle when deployed against real-world breaking news events. (3) Computational Inefficiency "
        "of End-to-End Multimodal LLMs: Massive multimodal language models incur prohibitive inference latency and exhibit hallucinations when external evidence is ambiguous."
    )

    add_heading_1("2.4 Research Gaps Identified")
    add_bullet("1. Conflation of Distinct Misinformation Tasks: ", "Existing systems collapse general misinformation prediction, out-of-context media detection, and fact-checking into an ambiguous monolithic score.")
    add_bullet("2. Neglect of Out-of-Context Media: ", "Current architectures predominantly detect forensic visual forgeries (deepfakes) while failing to catch 'cheap fakes' where completely unaltered photos are repurposed.")
    add_bullet("3. Absence of Live Web Grounding: ", "Most systems rely exclusively on closed-world training patterns rather than cross-referencing claims against active, authoritative news databases.")
    add_bullet("4. Lack of Modular Orchestration: ", "Frameworks lack dynamic routing to handle text-only, image-only, or text-image inputs through distinct, optimal execution graphs.")
    add_bullet("5. Opaque Decision Making: ", "Deep learning baselines fail to expose inspectable intermediate outputs (such as extracted OCR text, similarity metrics, and cited evidence URLs).")
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 3 - PROPOSED DESIGN / SOLUTION APPROACH
    # =========================================================================
    add_title("CHAPTER 3\nPROPOSED DESIGN / SOLUTION APPROACH", size=16, bold=True, space_after=18)
    add_heading_1("3.1 Requirements and Constraints")
    add_body(
        "The system must accept text and/or images, extract embedded text via Tesseract OCR, perform general misinformation classification, determine out-of-context status, and "
        "render fact-verification verdicts. The architecture must operate with low inference latency on standard consumer-grade hardware and maintain strict modular separation."
    )

    add_heading_1("3.2 Possible Approaches Considered")
    add_body(
        "Three design paradigms were evaluated: (1) End-to-end Multimodal LLMs (e.g., LLaVA) were rejected due to high GPU memory requirements (>24GB VRAM) and hallucination risk. "
        "(2) Early Fusion Concatenation was rejected due to opaque decision attribution. (3) Agent-Orchestrated Modular Late Fusion (Selected Approach) was chosen because it decouples "
        "fast statistical classification from thorough knowledge retrieval, operates efficiently on CPUs, and provides transparent, interpretable outputs."
    )

    add_heading_1("3.3 Proposed Approach / Methodology")
    add_body(
        "As depicted in Figure 1.1, the framework operates as an agentic system built on the Google Agent Development Kit (ADK). The root agent dynamically assesses input modalities "
        "and routes them through three specialized pipelines: Objective 1 (General Multimodal Detection), Objective 2 (Out-of-Context Detection), and Objective 3 (Evidence-Based Fact Verification)."
    )

    add_heading_1("3.4 Technical Justification and Supporting Analysis")
    add_heading_2("3.4.1 Objective 1: Multimodal Misinformation Detection Pipeline")
    add_body(
        "As shown in Figure 2.1, textual assertions are encoded via all-MiniLM-L6-v2, producing T in R^384. Visual assets are processed by CLIP ViT-B/32, producing I in R^512. "
        "Cross-modal semantic consistency is computed using normalized cosine similarity: S_TI = (T_CLIP · I_CLIP) / (||T_CLIP|| ||I_CLIP||). "
        "The concatenated 897-dimensional representation F_M = [T || I || S_TI] is normalized via StandardScaler and classified by an MLP (512 -> 128 -> 2)."
    )

    add_heading_2("3.4.2 Objective 2: Out-of-Context (OOC) Detection Pipeline")
    add_body(
        "As shown in Figure 3.1, both modalities are embedded in CLIP's shared 512-dimensional latent space (T_C, I_C in R^512), ensuring dimensional compatibility. "
        "To explicitly model cross-modal discrepancies, four feature blocks are assembled: (1) visual embedding I_C (512-d), (2) textual embedding T_C (512-d), "
        "(3) element-wise absolute difference |T_C - I_C| (512-d), (4) element-wise Hadamard product T_C ⊙ I_C (512-d), and (5) cosine similarity S_C (1-d). "
        "The resulting 2,049-dimensional vector is standardized and classified into In-Context or Out-of-Context."
    )

    add_heading_2("3.4.3 Objective 3: Evidence-Based Fact Verification Engine")
    add_body(
        "As shown in Figure 4.1, Gemini extracts atomic claims from user input and OCR text. Claims are queried against the Tavily Search API, which enforces domain-priority "
        "heuristics favoring credible news agencies (Reuters, AP, BBC) and official (.gov, .edu) sources. Gemini cross-examines the retrieved evidence against claims to render "
        "calibrated SUPPORTED, REFUTED, or UNCERTAIN verdicts along with source citations."
    )

    add_heading_1("3.5 Assumptions and Benchmarks")
    add_body(
        "The system assumes input text is in English and images meet minimum resolution standards (>100x100 pixels). The architecture is benchmarked against: "
        "Fakeddit (18,606 balanced samples for general multimodal detection), NewsCLIPpings (85,360 balanced samples for OOC detection), and FEVER (66 gold claims for fact verification)."
    )

    add_heading_1("3.6 Tools / Techniques Proposed")
    add_body("Table 3.1 outlines the primary technical frameworks utilized across the system.")

    t_tools = doc.add_table(rows=1, cols=3)
    t_tools.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_tools)
    t_tools_hdr = t_tools.rows[0].cells
    t_tools_hdr[0].text = "Component / Tool"
    t_tools_hdr[1].text = "Technical Specification"
    t_tools_hdr[2].text = "Architectural Role"
    for c in t_tools_hdr:
        c.paragraphs[0].runs[0].bold = True
        set_cell_background(c, "EAEAEA")
        set_cell_margins(c, top=80, bottom=80, left=100, right=100)

    tools_data = [
        ("all-MiniLM-L6-v2", "6-layer BERT, 384-dimensional dense output", "Semantic textual feature extraction for Objective 1."),
        ("CLIP ViT-B/32", "12-layer Vision Transformer, 512-d joint space", "Visual-linguistic representation and similarity scoring."),
        ("Tesseract OCR", "Optical Character Recognition Engine v5.0", "Extracting embedded textual claims from memes/images."),
        ("Scikit-Learn", "MLPClassifier, StandardScaler, LogisticRegression", "Dense neural and linear classification heads."),
        ("Google ADK", "Agent Development Kit (gemini-3.5-flash-lite)", "Autonomous multi-tool workflow orchestration."),
        ("Tavily Search API", "Neural domain-filtered web search engine", "Retrieval of credible journalistic and academic evidence."),
        ("FastAPI", "Python 3.11 asynchronous web framework", "RESTful API endpoints for backend inference service."),
        ("React + Vite", "Modern component-based JavaScript dashboard", "Interactive UI displaying multi-objective analysis results.")
    ]
    for row_data in tools_data:
        r = t_tools.add_row()
        for idx, val in enumerate(row_data):
            cell = r.cells[idx]
            cell.text = val
            cell.paragraphs[0].runs[0].font.size = Pt(10)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)

    add_caption("Table 3.1: Architectural specifications of proposed tools and software frameworks.")

    add_heading_1("3.7 Feasibility and Sustainability Considerations")
    add_body(
        "Technical feasibility is ensured through frozen transformer encoders that execute with a memory footprint under 2.5 GB RAM on commodity CPUs. Economic and environmental "
        "sustainability are achieved by avoiding costly end-to-end VLM pretraining and minimizing web API queries through local feature caching."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 4 - PRELIMINARY DESIGN, ANALYSIS AND PHASE-I PROGRESS
    # =========================================================================
    add_title("CHAPTER 4\nPRELIMINARY DESIGN, ANALYSIS AND PHASE–I PROGRESS", size=16, bold=True, space_after=18)
    add_heading_1("4.1 Phase–I Activities and Progress")
    add_body(
        "During Phase–I, the core data preprocessing, feature engineering, model training, evaluation, and user dashboard integration were successfully executed. "
        "Both the Fakeddit and NewsCLIPpings benchmarks were preprocessed into balanced splits, feature matrices were saved, classification baselines were trained, "
        "and agentic fact verification was benchmarked."
    )

    add_heading_1("4.2 Preliminary Design / Model / Calculations")
    add_body("Table 4.1 outlines the exact sample counts across splits for both primary experimental datasets.")

    t_data = doc.add_table(rows=1, cols=7)
    t_data.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_data)
    for idx, name in enumerate(["Dataset", "Target Task", "Train", "Val", "Test", "Total", "Class Distribution"]):
        cell = t_data.rows[0].cells[idx]
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "EAEAEA")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

    for row_d in [
        ("Fakeddit", "Objective 1 (Multimodal)", "14,866", "1,874", "1,866", "18,606", "50% Misinfo / 50% Non-Misinfo"),
        ("NewsCLIPpings", "Objective 2 (OOC)", "71,072", "7,024", "7,264", "85,360", "50% In-Context / 50% Out-of-Context")
    ]:
        r = t_data.add_row()
        for idx, val in enumerate(row_d):
            c = r.cells[idx]
            c.text = val
            c.paragraphs[0].runs[0].font.size = Pt(10)
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)

    add_caption("Table 4.1: Dataset distribution used in Phase–I experiments.")

    add_heading_1("4.3 Preliminary Implementation and Benchmark Results")
    add_heading_2("4.3.1 Multimodal Classification Results (Objective 1)")
    add_body("Table 4.2 presents performance across feature configurations on the Fakeddit test split.")

    t_res1 = doc.add_table(rows=1, cols=6)
    t_res1.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_res1)
    for idx, name in enumerate(["Modality Configuration", "Feature Dims", "Accuracy", "Precision", "Recall", "F1-Score"]):
        cell = t_res1.rows[0].cells[idx]
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "EAEAEA")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

    for row_d in [
        ("Text-only (MiniLM)", "384", "78.14%", "77.20%", "79.85%", "78.50%"),
        ("Image-only (CLIP ViT-B/32)", "512", "85.58%", "82.81%", "89.82%", "86.17%"),
        ("Text + Image Fusion", "896", "88.96%", "87.28%", "91.21%", "89.20%"),
        ("Text + Image + Consistency (Full)", "897", "89.34%", "87.15%", "92.28%", "89.64%")
    ]:
        r = t_res1.add_row()
        for idx, val in enumerate(row_d):
            c = r.cells[idx]
            c.text = val
            c.paragraphs[0].runs[0].font.size = Pt(10)
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)

    add_caption("Table 4.2: Performance comparison of multimodal models on Fakeddit.")

    add_heading_2("4.3.2 Out-of-Context Classification Results (Objective 2)")
    add_body("Table 4.3 reports results on the NewsCLIPpings test partition (7,264 samples). As shown in Figure 5.1, both MLP and Logistic Regression achieve AUC > 0.76.")

    t_res2 = doc.add_table(rows=1, cols=6)
    t_res2.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_res2)
    for idx, name in enumerate(["Classifier Architecture", "Scaler", "Accuracy", "OOC Precision", "OOC Recall", "OOC F1-Score"]):
        cell = t_res2.rows[0].cells[idx]
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "EAEAEA")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

    for row_d in [
        ("MLP Classifier (512 -> 128)", "StandardScaler", "70.29%", "73.64%", "63.22%", "68.03%"),
        ("Logistic Regression (L2)", "StandardScaler", "69.64%", "71.12%", "66.16%", "68.55%")
    ]:
        r = t_res2.add_row()
        for idx, val in enumerate(row_d):
            c = r.cells[idx]
            c.text = val
            c.paragraphs[0].runs[0].font.size = Pt(10)
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)

    add_caption("Table 4.3: Performance of out-of-context detection models on NewsCLIPpings.")

    add_heading_2("4.3.3 Evidence-Based Fact Verification Results (Objective 3)")
    add_body("Table 4.4 reports the evaluation of the agentic verification engine on 66 gold benchmark claims from the FEVER dataset.")

    t_res3 = doc.add_table(rows=1, cols=4)
    t_res3.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_res3)
    for idx, name in enumerate(["Evaluation Metric", "Overall (66 Claims)", "Sentence-Level (43 Claims)", "Page-Level (23 Claims)"]):
        cell = t_res3.rows[0].cells[idx]
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "EAEAEA")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

    for row_d in [
        ("Accuracy", "84.85%", "76.74%", "100.00%"),
        ("Macro Precision (Supported/Refuted)", "98.53%", "97.83%", "100.00%"),
        ("Macro Recall (Supported/Refuted)", "84.47%", "75.33%", "100.00%"),
        ("Macro F1-Score", "90.35%", "83.31%", "100.00%"),
        ("SUPPORTED Class F1", "0.9706", "0.9565", "1.0000"),
        ("REFUTED Class F1", "0.8364", "0.7097", "1.0000"),
        ("Total UNCERTAIN Predictions", "9", "9", "0")
    ]:
        r = t_res3.add_row()
        for idx, val in enumerate(row_d):
            c = r.cells[idx]
            c.text = val
            c.paragraphs[0].runs[0].font.size = Pt(10)
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)

    add_caption("Table 4.4: Fact verification benchmark performance on the FEVER dataset.")

    add_heading_1("4.4 Preliminary Checks, Tests and Observations")
    add_heading_2("4.4.1 Analysis of the UNCERTAIN Prediction Class")
    add_body(
        "Analysis of the confusion matrix revealed that out of 9 total UNCERTAIN predictions, 1 was ground-truth SUPPORTED and 8 were ground-truth REFUTED. "
        "In automated fact checking, absence of evidence is not proof of falsity. When search returns ambiguous evidence, the model issues UNCERTAIN rather than "
        "hallucinating a refutation. This keeps precision on REFUTED at 100%, demonstrating that UNCERTAIN serves as an indispensable safety filter."
    )

    add_heading_1("4.5 Challenges and Decisions")
    add_bullet("1. Hardcoded Tesseract Paths: ", "Resolved by introducing dynamic environment variable discovery with defensive fallback logging.")
    add_bullet("2. OOC False-Negative Rate: ", "The default 0.5 decision threshold yielded 63.22% recall. Validation tuning to tau = 0.485 raises recall to 69.36% without retraining.")
    add_bullet("3. Search API Rate Limits: ", "Mitigated by introducing exponential backoff inside the ADK agent tool wrapper.")
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 5 - EXPECTED OUTCOMES AND PHASE-II PLAN
    # =========================================================================
    add_title("CHAPTER 5\nEXPECTED OUTCOMES AND PHASE–II PLAN", size=16, bold=True, space_after=18)
    add_heading_1("5.1 Expected Outcomes Linked to Objectives")
    add_body("Table 5.1 maps the four core project objectives to Phase–I completion status and Phase–II deliverables.")

    t_out = doc.add_table(rows=1, cols=4)
    t_out.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_out)
    for idx, name in enumerate(["Objective", "Target Deliverable", "Phase–I Status", "Planned Phase–II Completion"]):
        cell = t_out.rows[0].cells[idx]
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "EAEAEA")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

    for row_d in [
        ("Objective 1 (Multimodal)", "Fused 897-D MLP achieving >=89% accuracy on Fakeddit.", "Completed (89.34% Acc)", "Model calibration and export."),
        ("Objective 2 (Out-of-Context)", "2,049-D feature interaction pipeline detecting OOC media.", "Completed (70.29% Acc)", "Threshold calibration & LightGBM candidate."),
        ("Objective 3 (Fact Verification)", "Agentic fact-checking pipeline via Tavily and Gemini.", "Completed (84.85% Acc on FEVER)", "Entity disambiguation and batching."),
        ("Objective 4 (Video Misinformation)", "Temporal keyframe sampling and audio transcription engine.", "Design Complete", "Primary Deliverable of Phase–II.")
    ]:
        r = t_out.add_row()
        for idx, val in enumerate(row_d):
            c = r.cells[idx]
            c.text = val
            c.paragraphs[0].runs[0].font.size = Pt(10)
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)

    add_caption("Table 5.1: Mapping of project objectives to deliverables and milestones.")

    add_heading_1("5.2 Project Plan, Milestones and Timeline")
    add_body("Table 5.2 outlines the structured 16-week milestone schedule for Phase–II development.")

    t_mile = doc.add_table(rows=1, cols=4)
    t_mile.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_mile)
    for idx, name in enumerate(["Milestone #", "Target Weeks", "Planned Technical Activity", "Key Deliverable"]):
        cell = t_mile.rows[0].cells[idx]
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "EAEAEA")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

    for row_d in [
        ("M1", "Weeks 1–3", "Video Ingestion Pipeline: Keyframe sampling via OpenCV, audio via Whisper.", "Working video preprocessing module."),
        ("M2", "Weeks 4–6", "Video Multimodal Fusion: Temporal modeling across keyframe embeddings.", "Video misinformation classification model."),
        ("M3", "Weeks 7–9", "Contextual Memory Engine: Vector database (ChromaDB) for historical debunks.", "Sub-second retrieval of debunked claims."),
        ("M4", "Weeks 10–12", "Adaptive Trust Fusion: Dynamic weighting network for modal confidence scores.", "Calibrated joint prediction head."),
        ("M5", "Weeks 13–14", "Comprehensive System Integration: Wiring video tools into Google ADK and UI.", "End-to-end full-stack platform."),
        ("M6", "Weeks 15–16", "Final Benchmarking, User Acceptance Testing, and Thesis Preparation.", "Final Project Report and viva presentation.")
    ]:
        r = t_mile.add_row()
        for idx, val in enumerate(row_d):
            c = r.cells[idx]
            c.text = val
            c.paragraphs[0].runs[0].font.size = Pt(10)
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)

    add_caption("Table 5.2: Phase–II milestone schedule.")

    add_heading_1("5.3 Work Planned for Phase–II")
    add_bullet("1. Video Misinformation Ingestion: ", "Decompose video streams into scene-change keyframes via perceptual hashing and extract audio transcripts using open-source Whisper models.")
    add_bullet("2. Contextual Memory Engine: ", "Integrate a local ChromaDB vector index populated with Snopes and PolitiFact debunks for rapid nearest-neighbor matching.")
    add_bullet("3. Adaptive Trust Network: ", "Formulate an attention-weighted gating mechanism to dynamically down-weight degraded or low-confidence modalities.")
    add_bullet("4. Interactive Dashboard Enhancements: ", "Expose cross-modal similarity heatmaps and clickable evidence links in the React UI.")

    add_heading_1("5.4 Conclusions from Phase–I")
    add_body(
        "Phase–I successfully demonstrated that uniting multimodal feature extraction, cross-modal interaction engineering, and agent-based evidence retrieval provides a robust, "
        "interpretable approach to online misinformation detection. The 89.34% Fakeddit accuracy, 70.29% NewsCLIPpings OOC accuracy, and 84.85% FEVER verification accuracy establish "
        "a solid foundation for Phase–II development."
    )
    doc.add_page_break()

    # =========================================================================
    # REFERENCES
    # =========================================================================
    add_title("REFERENCES", size=16, bold=True, space_after=18)
    refs = [
        "[1] F. Alam, S. Cresci, T. Chakraborty, F. Silvestri, D. Dimitrov, G. Da San Martino, S. Shaar, H. Firooz, and P. Nakov, “A survey on multimodal disinformation detection,” in Proc. 29th Int. Conf. Comput. Linguist. (COLING), 2022, pp. 6625–6643.",
        "[2] S. Hangloo and B. Arora, “Combating multimodal fake news on social media: Methods, datasets, and future perspective,” Multimedia Systems, vol. 28, no. 6, pp. 2391–2422, 2022.",
        "[3] C. Comito, L. Caroprese, and E. Zumpano, “Multimodal fake news detection on social media: A survey of deep learning techniques,” Social Network Analysis and Mining, vol. 13, no. 1, p. 101, 2023.",
        "[4] K. Nakamura, S. Levy, and W. Y. Wang, “Fakeddit: A new multimodal benchmark dataset for fine-grained fake news detection,” in Proc. 12th Lang. Resour. Eval. Conf. (LREC), 2020, pp. 6149–6157.",
        "[5] N. Micallef, M. Sandoval-Castaneda, A. Cohen, M. Ahamad, S. Kumar, and N. Memon, “Cross-platform multimodal misinformation: Taxonomy, characteristics and detection for textual posts and videos,” in Proc. Int. AAAI Conf. Web Soc. Media (ICWSM), 2022, pp. 651–662.",
        "[6] P. Qi, Z. Yan, W. Hsu, and M. L. Lee, “Sniffer: Multimodal large language model for explainable out-of-context misinformation detection,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024, pp. 13052–13062.",
        "[7] S.-I. Papadopoulos, C. Koutlis, S. Papadopoulos, and P. C. Petrantonakis, “Similarity over factuality: Are we making progress on multimodal out-of-context misinformation detection?” in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2025, pp. 5041–5050.",
        "[8] Y. Cai, J. Li, Z. Li, W. Chen, R. Lan, X. Xie, X. Luo, and G. Li, “Deepshield: Fortifying deepfake video detection with local and global forgery analysis,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2025, pp. 12524–12534.",
        "[9] Z. Zhou, Y. Luo, Y. Wu, K. Sun, J. Ji, K. Yan, S. Ding, X. Sun, Y. Wu, and R. Ji, “Aigi-holmes: Towards explainable and generalizable ai-generated image detection via multimodal large language models,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2025, pp. 18746–18758.",
        "[10] Y. Zhang, D. She, B. Ji, Q. Geng, Z. Zhou, and Y. Wang, “Vmd-fact: A new video dataset and mllm-based method for detecting realistic ai-generated video misinformation,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2026, pp. 21284–21294.",
        "[11] Z. Chrysidis, S.-I. Papadopoulos, and S. Papadopoulos, “The synthetic media shift: Tracking the rise, virality, and detectability of ai-generated multimodal misinformation,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW), 2026, pp. 8626–8635.",
        "[12] S.-I. Papadopoulos, C. Koutlis, S. Papadopoulos, and P. C. Petrantonakis, “Red-dot: Multimodal fact-checking via relevant evidence detection,” IEEE Trans. Comput. Soc. Syst., vol. 12, no. 6, pp. 4231–4240, 2025.",
        "[13] A. U. Dey, M. J.-U.-R. Awan, G. Channing, C. Schroeder de Witt, and J. Collomosse, “Fact-checking with contextual narratives: Leveraging retrieval-augmented llms for social media analysis,” IEEE Trans. Comput. Soc. Syst., vol. 13, no. 3, 2026.",
        "[14] H. Liu, W. Wang, H. Sun, A. Rocha, and H. Li, “Robust domain misinformation detection via multi-modal feature alignment,” IEEE Trans. Inf. Forensics Secur., vol. 19, pp. 793–806, 2024.",
        "[15] Y. Li, Y. Yang, Z. Tan, H. Liu, W. Chen, X. Zhou, and Z. Lei, “Unleashing the potential of consistency learning for detecting and grounding multi-modal media manipulation,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2025, pp. 9242–9252.",
        "[16] A. Kumar and J. W. Taylor, “Feature importance in the age of explainable ai: Case study of detecting fake news & misinformation via a multi-modal framework,” Eur. J. Oper. Res., vol. 317, no. 2, pp. 401–413, 2024.",
        "[17] G. P. Delvecchio, H. H. Nguyen, and I. Echizen, “Zero-shot warning generation for misinformative multimodal content,” in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. Workshops (WACVW), 2025, pp. 785–794."
    ]
    for r_txt in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(r_txt)
        r.font.size = Pt(10.5)
    doc.add_page_break()

    # =========================================================================
    # APPENDIX A & B
    # =========================================================================
    add_title("APPENDIX A\nCONTRIBUTION OF TEAM MEMBERS", size=16, bold=True, space_after=18)
    add_body("Table A.1 lists the registration and department details of all team members.")

    t_app1 = doc.add_table(rows=1, cols=4)
    t_app1.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_app1)
    for idx, name in enumerate(["S. No.", "Student Name", "Registration No.", "Department"]):
        cell = t_app1.rows[0].cells[idx]
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "EAEAEA")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

    for row_d in [
        ("1", "K. Varshith", "23071A67F7", "B.Tech. CSE – Data Science"),
        ("2", "M. Kousthub", "23071A67F8", "B.Tech. CSE – Data Science"),
        ("3", "M. Rajashekar", "23071A67G3", "B.Tech. CSE – Data Science"),
        ("4", "N. Naashritha", "23071A67G4", "B.Tech. CSE – Data Science")
    ]:
        r = t_app1.add_row()
        for idx, val in enumerate(row_d):
            c = r.cells[idx]
            c.text = val
            c.paragraphs[0].runs[0].font.size = Pt(10)
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)

    add_caption("Table A.1: Team member details.")

    add_body("Table A.2 details the individual stage-wise technical contributions.")

    t_app2 = doc.add_table(rows=1, cols=5)
    t_app2.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_app2)
    for idx, name in enumerate(["Stage", "K. Varshith", "M. Kousthub", "M. Rajashekar", "N. Naashritha"]):
        cell = t_app2.rows[0].cells[idx]
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        set_cell_background(cell, "EAEAEA")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

    for row_d in [
        ("Literature Survey", "OOC detection methods & NewsCLIPpings", "Agentic AI frameworks & Google ADK", "Multimodal fusion architectures", "Fact-verification & web retrieval"),
        ("System Architecture", "OOC 2,049-D feature engineering design", "Google ADK root agent & coordination", "897-D multimodal feature fusion design", "FastAPI backend & routing design"),
        ("Dataset Engineering", "NewsCLIPpings validation & balancing", "FEVER claim extraction & formatting", "Fakeddit TSV filtering & image check", "Unit-norm feature extraction scripts"),
        ("Model Development", "Out-of-Context MLP & LR training", "Gemini verification prompt engineering", "Multimodal MLP classifier training", "Tesseract OCR integration & errors"),
        ("Frontend & Serving", "Threshold calibration logic & ROC", "React + Vite UI dashboard cards", "FastAPI endpoints & server tests", "Streamlit demo application"),
        ("Testing & Evaluation", "OOC accuracy, recall & ROC-AUC", "FEVER 66-claim benchmark evaluation", "Ablation studies on Fakeddit splits", "Error analysis on UNCERTAIN cases"),
        ("Report Preparation", "Chapter 3 (Proposed Design) & Abstract", "Chapter 1 & Chapter 5 (Phase–II)", "Chapter 4 (Implementation & Results)", "Chapter 2 (Literature Review)")
    ]:
        r = t_app2.add_row()
        for idx, val in enumerate(row_d):
            c = r.cells[idx]
            c.text = val
            c.paragraphs[0].runs[0].font.size = Pt(9.5)
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)

    add_caption("Table A.2: Contribution summary across development stages.")

    p_app_dec = doc.add_paragraph()
    p_app_dec.paragraph_format.space_before = Pt(20)
    p_app_dec.add_run(
        "We, the undersigned members of the project team, certify that the contributions listed above represent the work carried out "
        "during Phase–I of the Major Project titled “MULTIMODAL MISINFORMATION DETECTION ON SOCIAL MEDIA USING AI.”\n\n"
        "Signatures:\n"
        "1. K. Varshith (23071A67F7)       __________________\n"
        "2. M. Kousthub (23071A67F8)      __________________\n"
        "3. M. Rajashekar (23071A67G3)     __________________\n"
        "4. N. Naashritha (23071A67G4)     __________________\n"
    )
    doc.add_page_break()

    # APPENDIX B
    add_title("APPENDIX B\nRELEVANCE TO SUSTAINABLE DEVELOPMENT GOALS (SDGs)", size=16, bold=True, space_after=18)
    add_body("This appendix outlines the direct alignment of the project with the United Nations Sustainable Development Goals (UN SDGs).")
    
    add_heading_2("SDG 16: Peace, Justice, and Strong Institutions")
    add_body(
        "Target 16.10: Ensure public access to information and protect fundamental freedoms.\n"
        "Relevance: Digital disinformation campaigns frequently incite socio-political polarization and institutional distrust. "
        "By automating the identification of out-of-context media and fabricated narratives, this platform fortifies public information integrity "
        "and fosters transparent democratic communication."
    )

    add_heading_2("SDG 9: Industry, Innovation, and Infrastructure")
    add_body(
        "Target 9.5: Enhance scientific research and upgrade the technological capabilities of industrial sectors.\n"
        "Relevance: The project introduces innovative agent-orchestrated multimodal intelligence, demonstrating that high-performance AI moderation tools "
        "can be deployed efficiently on standard computing infrastructure without excessive energy consumption or monolithic LLM overhead."
    )

    add_heading_2("SDG 4: Quality Education")
    add_body(
        "Target 4.7: Ensure that all learners acquire knowledge and promote media literacy in the digital era.\n"
        "Relevance: Rather than rendering opaque, binary predictions, the framework provides transparent evidence rationales, cited journalistic URLs, "
        "and explains why content is out-of-context. This promotes digital media literacy and empowers citizens to critically interrogate social media narratives."
    )

    # Save
    out_file = Path("MULTIMODAL_MISINFORMATION_DETECTION_PHASE_1_REPORT.docx")
    doc.save(out_file)
    print(f"Report successfully generated and saved to: {out_file.resolve()}")

if __name__ == "__main__":
    build_report()

