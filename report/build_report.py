# -*- coding: utf-8 -*-
"""Assemble the full Word report from the saved result tables.

Usage:
    python report/build_report.py
Outputs:
    报告_基于机器学习的30天再入院风险预测.docx  (in the project root)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from docx.enum.section import WD_SECTION  # noqa: E402
from docx.shared import Cm  # noqa: E402

from data_ctx import Ctx  # noqa: E402
from docx_helpers import (add_footer_page_number, add_header_text,  # noqa: E402
                          init_document, page_break, set_page_numbering)
import sec_back  # noqa: E402
import sec_data  # noqa: E402
import sec_front  # noqa: E402
import sec_method  # noqa: E402
import sec_results  # noqa: E402

REPO_URL = "https://github.com/20245618/diabetes-readmission-ml"
OUT = ROOT / "报告_基于机器学习的30天再入院风险预测.docx"
HEADER = "东北大学 · 机器学习课程项目报告　　30 天再入院风险预测的端到端研究"


def _setup(section):
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2.54)
    section.left_margin = section.right_margin = Cm(3.0)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)


def _log(msg):
    print(f"[build] {msg}", flush=True)


def main():
    _log("loading results")
    c = Ctx()
    c.repo_url = REPO_URL
    doc = init_document()
    _setup(doc.sections[0])

    # --- cover (no header / footer) -------------------------------------
    sec_front.cover(doc, c)

    # --- front matter: roman page numbers -------------------------------
    s1 = doc.add_section(WD_SECTION.NEW_PAGE)
    _setup(s1)
    set_page_numbering(s1, "upperRoman", 1)
    add_footer_page_number(s1)
    add_header_text(s1, HEADER)
    sec_front.abstract_cn(doc, c)
    page_break(doc)
    sec_front.abstract_en(doc, c)
    page_break(doc)
    sec_front.toc(doc, c)

    # --- body: arabic page numbers starting from 1 ----------------------
    s2 = doc.add_section(WD_SECTION.NEW_PAGE)
    _setup(s2)
    set_page_numbering(s2, "decimal", 1)
    add_footer_page_number(s2)
    add_header_text(s2, HEADER)

    _log("chapter1")
    sec_data.chapter1(doc, c)
    _log("chapter2")
    sec_data.chapter2(doc, c)
    _log("chapter3")
    sec_method.chapter3(doc, c)
    _log("chapter4")
    sec_method.chapter4(doc, c)
    _log("chapter5")
    sec_results.chapter5(doc, c)
    _log("chapter6")
    sec_back.chapter6(doc, c)
    _log("chapter7")
    sec_back.chapter7(doc, c)
    _log("references")
    sec_back.references(doc)
    _log("appendix")
    sec_back.appendix(doc, c)

    _log(f"saving to {OUT}")
    doc.save(OUT)
    print(f"saved: {OUT}  ({OUT.stat().st_size/1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    main()