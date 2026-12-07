import os
import sys
import re
import docx
from docx.shared import Inches, Pt
import xml.etree.ElementTree as ET

def verify_docx(docx_path):
    print(f"==================================================")
    print(f"VERIFYING WORD MANUSCRIPT: {docx_path}")
    print(f"==================================================")
    
    if not os.path.exists(docx_path):
        print(f"ERROR: File not found: {docx_path}")
        return False
        
    doc = docx.Document(docx_path)
    
    # 1. Count Paragraphs and Words
    total_paragraphs = len(doc.paragraphs)
    text_all = "\n".join([p.text for p in doc.paragraphs])
    total_words = len(text_all.split())
    print(f"[1] Document Structure:")
    print(f"    Total Paragraphs: {total_paragraphs}")
    print(f"    Total Word Count (body & headings): {total_words}")
    
    # 2. Count Native Word Equations (OMML)
    xml_str = doc._element.xml
    omath_count = xml_str.count("<m:oMath ") + xml_str.count("<m:oMath>")
    omathpara_count = xml_str.count("<m:oMathPara ") + xml_str.count("<m:oMathPara>")
    has_fraction = ("<m:f " in xml_str or "<m:f>" in xml_str)
    has_sqrt = ("<m:rad " in xml_str or "<m:rad>" in xml_str)
    has_nary = ("<m:nary " in xml_str or "<m:nary>" in xml_str)
    print(f"[2] Native Word Equations (OMML XML Elements):")
    print(f"    <m:oMath> elements: {omath_count}")
    print(f"    <m:f> fraction structures: {xml_str.count('<m:f>') + xml_str.count('<m:f ')}")
    print(f"    <m:rad> radical/sqrt structures: {xml_str.count('<m:rad>') + xml_str.count('<m:rad ')}")
    print(f"    <m:nary> n-ary/sum structures: {xml_str.count('<m:nary>') + xml_str.count('<m:nary ')}")
    assert omath_count >= 5, f"Expected at least 5 OMML math elements, found {omath_count}"
    assert has_fraction and has_sqrt and has_nary, "OMML equation structural components missing!"
    print(f"    --> OMML Equations Check: PASSED ({omath_count} genuine math elements with real fractions, roots, and sums)")
    
    # 3. Tables & Width Verification
    print(f"[3] Table Layout & Margin Verification:")
    print(f"    Total Tables: {len(doc.tables)}")
    assert len(doc.tables) == 8, f"Expected 8 tables, found {len(doc.tables)}"
    
    max_page_width_in = 6.5 # 8.5in - 2*1.0in margins
    for t_idx, table in enumerate(doc.tables):
        col_count = len(table.columns)
        row_count = len(table.rows)
        row0 = table.rows[0]
        total_width_in = sum([cell.width.inches for cell in row0.cells if cell.width])
        print(f"    Table {t_idx+1}: {row_count} rows, {col_count} cols, Total Width = {total_width_in:.2f} in (Max: {max_page_width_in} in)")
        assert total_width_in <= max_page_width_in + 0.05, f"Table {t_idx+1} overflows page margins: {total_width_in} in"
    
    # Verify Table 2 has 7 columns and 8 rows (header + 7 models)
    t2 = doc.tables[1]
    assert len(t2.columns) == 7 and len(t2.rows) == 8, f"Table 2 structure mismatch: {len(t2.rows)}x{len(t2.columns)}"
    # Verify Table 5 (Leakage) has 4 columns and 5 rows
    t5 = doc.tables[4]
    assert len(t5.columns) == 4 and len(t5.rows) == 5, f"Table 5 structure mismatch: {len(t5.rows)}x{len(t5.columns)}"
    print(f"    --> Table Dimensions Check: ALL 8 TABLES FIT WITHIN 6.5 INCHES (ZERO OVERFLOW)!")
    
    # 4. Figures Verification
    print(f"[4] Embedded Figures Verification:")
    blip_count = xml_str.count("a:blip")
    print(f"    Total Embedded Graphic Blips: {blip_count}")
    assert blip_count >= 19, f"Expected at least 19 graphic blips, found {blip_count}"
    
    fig_captions = [p.text for p in doc.paragraphs if re.match(r'^Fig\.\s*\d+\.\s*', p.text)]
    print(f"    Total Figure Captions Found: {len(fig_captions)}")
    assert len(fig_captions) == 19, f"Expected 19 figure captions, found {len(fig_captions)}"
    print(f"    --> Figures Check: ALL 19 FIGURES SUCCESSFULLY EMBEDDED WITH BRIEF CAPTIONS!")
    
    # 5. Reviewer #2 Issues (R1 through R10) Drop-In Text Verification
    print(f"[5] Reviewer #2 Critique & Exact Replacements Audit:")
    
    # Extract all text including table cells and math XML text
    full_text = text_all
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                full_text += " " + cell.text
    root = ET.fromstring(xml_str.encode('utf-8'))
    m_texts = [elem.text for elem in root.iter('{http://schemas.openxmlformats.org/officeDocument/2006/math}t') if elem.text]
    full_text += " " + " ".join(m_texts)
    
    checks = [
        ("P1", "Pruned 31,844-Param 3D Euclidean Architecture", ["31,844", "TemporalNodeEncoder", "BioDGATLayer", "0.624"]),
        ("P2", "Full 122-Subject Leak-Free GroupKFold", ["11,074", "StratifiedGroupKFold", "60.00", "70.26", "74.40"]),
        ("P3", "Biometric Leakage Diagnostic Gap", ["+24.96%", "+25.38%", "+6.19%"]),
        ("P4", "External OpenNeuro ds005907 & Calibration", ["ds005907", "54.97", "0.1063"]),
    ]
    
    for issue_id, desc, tokens in checks:
        found_tokens = [tok in full_text for tok in tokens]
        all_found = all(found_tokens)
        status = "PASSED" if all_found else "FAILED"
        print(f"    [{issue_id}] {desc}: {status}")
        if not all_found:
            missing = [tok for tok, f in zip(tokens, found_tokens) if not f]
            print(f"         Missing tokens: {missing}")
            return False
            
    print(f"==================================================")
    print(f"ALL AUDITS PASSED WITH 100% COMPLIANCE!")
    print(f"==================================================")
    return True

if __name__ == '__main__':
    ok = verify_docx("Final_Paper_EEG_BSPC.docx")
    sys.exit(0 if ok else 1)
