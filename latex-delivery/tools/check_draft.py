#!/usr/bin/env python3
"""Check the generated LaTeX project against the Markdown final draft."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
MD_CANDIDATES = [
    REPO / "review" / "社交网络链路预测中的方法比较研究_润色定稿.md",
    REPO / "review" / "社交网络链路预测中的方法比较研究.md",
    ROOT / "社交网络链路预测中的方法比较研究.md",
]
MD_PATH = next((path for path in MD_CANDIDATES if path.exists()), MD_CANDIDATES[0])

TABLE_IDS = [
    "1", "2a", "2b", "3", "4a", "4b", "5", "6", "7a", "7b", "8", "9",
    "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "A11", "A12", "A13",
]
FIG_LABELS = ["fig:decomp", "fig:degree", "fig:hard", "fig:fusion", "fig:ocn"]
TABLE_MARK_RE = re.compile(r"`?\{\{TABLE:([A-Za-z0-9]+)\}\}`?")
FIG_MARK_RE = re.compile(r"`?\{\{FIGURE:([^}]+)\}\}`?")
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_md_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    rows = []
    for line in lines:
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    header = rows[0]
    body = [r for r in rows[1:] if not all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in r)]
    return header, body


def normalize_cell(text: str) -> str:
    text = text.strip()
    text = text.replace("**", "")
    text = re.sub(r"\\textbf\{([^}]*)\}", r"\1", text)
    text = text.replace(r"\(\pm\)", "±").replace(r"\pm", "±")
    text = text.replace(r"\(\ge\)", "≥").replace(r"\ge", "≥")
    text = text.replace(r"\(10^{-5}\)", "10⁻⁵")
    text = text.replace("--", "–").replace("−", "-")
    text = text.replace(r"\%", "%")
    text = text.replace(r"\newline{}", "").replace(r"\linebreak{}", "")
    text = text.replace(r"\newline", "").replace(r"\linebreak", "")
    text = re.sub(r"\\\(|\\\)", "", text)
    text = re.sub(r"\s+", "", text)
    return text


def extract_md_tables(md: str) -> dict[str, tuple[list[str], list[list[str]]]]:
    lines = md.splitlines()
    tables = {}
    i = 0
    while i < len(lines):
        mark = TABLE_MARK_RE.fullmatch(lines[i].strip())
        if mark:
            table_id = mark.group(1)
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            tbl = []
            while j < len(lines) and lines[j].startswith("|"):
                tbl.append(lines[j])
                j += 1
            tables[table_id] = parse_md_table(tbl)
            i = j
            continue
        i += 1
    return tables


def extract_tex_table(path: Path) -> tuple[str, list[list[str]]]:
    text = path.read_text(encoding="utf-8")
    num = re.search(r"\\renewcommand\{\\thetable\}\{([^}]+)\}", text)
    if not num:
        raise ValueError(f"missing table number in {path}")
    rows = []
    in_body = False
    for line in text.splitlines():
        if r"\midrule" in line:
            in_body = True
            continue
        if r"\bottomrule" in line:
            break
        if in_body and "&" in line:
            cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
            rows.append(cells)
    return num.group(1), rows


def body_without_refs(md: str) -> str:
    start = md.index("# 摘要")
    refs = md.index("# 参考文献")
    appendix = md.index("# 附录 A")
    return md[start:refs] + "\n" + md[appendix:]


def main() -> int:
    errors: list[str] = []
    md = MD_PATH.read_text(encoding="utf-8")
    md_tables = extract_md_tables(md)
    if list(md_tables) != TABLE_IDS:
        errors.append(f"markdown table ids {list(md_tables)} != {TABLE_IDS}")

    data_rows = 0
    for table_id in TABLE_IDS:
        header, rows = md_tables[table_id]
        data_rows += len(rows)
        tex_path = ROOT / "tables" / f"tab-{table_id}.tex"
        if not tex_path.exists():
            errors.append(f"missing {tex_path.name}")
            continue
        tex_id, tex_rows = extract_tex_table(tex_path)
        if tex_id != table_id:
            errors.append(f"{tex_path.name} number {tex_id} != {table_id}")
        if len(tex_rows) != len(rows):
            errors.append(f"table {table_id} row count {len(tex_rows)} != {len(rows)}")
            continue
        for r_idx, (md_row, tex_row) in enumerate(zip(rows, tex_rows), start=1):
            if len(md_row) != len(tex_row):
                errors.append(f"table {table_id} row {r_idx} column mismatch")
                continue
            for c_idx, (md_cell, tex_cell) in enumerate(zip(md_row, tex_row), start=1):
                if normalize_cell(md_cell) != normalize_cell(tex_cell):
                    errors.append(
                        f"table {table_id} r{r_idx}c{c_idx}: {md_cell!r} != {tex_cell!r}"
                    )
        if table_id == "4a" and any("≥ 3" in c or "至少" in c for c in header[4:]):
            errors.append("table 4a unexpectedly contains a LastFM ≥3 column")

    if data_rows != 260:
        errors.append(f"markdown data rows {data_rows} != 260")

    fig_marks = FIG_MARK_RE.findall(md)
    if len(fig_marks) != 5:
        errors.append(f"figure marks {len(fig_marks)} != 5")
    math_blocks = len(re.findall(r"^```math$", md, flags=re.M))
    if math_blocks != 13:
        errors.append(f"math blocks {math_blocks} != 13")

    section_order = ["abstract", "sec1", "sec2", "sec3", "sec4", "sec5", "sec6", "sec7", "sec8", "appendix"]
    tex_all = "\n".join((ROOT / "sections" / f"{name}.tex").read_text(encoding="utf-8") for name in section_order)
    tex_all += "\n" + (ROOT / "report.tex").read_text(encoding="utf-8")
    for label in FIG_LABELS:
        if rf"\label{{{label}}}" not in tex_all:
            errors.append(f"missing figure label {label}")
        if rf"\ref{{{label}}}" not in tex_all:
            errors.append(f"missing figure ref {label}")
    fig_envs = len(re.findall(r"\\begin\{figure\}", tex_all))
    if fig_envs != 5:
        errors.append(f"figure environments {fig_envs} != 5")
    eq_envs = len(re.findall(r"\\begin\{equation\}", tex_all))
    if eq_envs != 13:
        errors.append(f"equation environments {eq_envs} != 13")

    for table_id in TABLE_IDS:
        if rf"\label{{tab:{table_id}}}" not in (ROOT / "tables" / f"tab-{table_id}.tex").read_text(encoding="utf-8"):
            errors.append(f"missing label tab:{table_id}")

    body = body_without_refs(md)
    md_cites = CITE_RE.findall(body)
    if len(md_cites) != 54:
        errors.append(f"markdown citation combinations {len(md_cites)} != 54")
    tex_cites = re.findall(r"\\cite\{([^}]+)\}", tex_all)
    if len(tex_cites) != 54:
        errors.append(f"tex citation combinations {len(tex_cites)} != 54")
    for md_cite, tex_cite in zip(md_cites, tex_cites):
        md_keys = ",".join(f"ref{n.strip()}" for n in md_cite.split(","))
        if md_keys != tex_cite:
            errors.append(f"citation mismatch {md_cite} vs {tex_cite}")

    refs_tex = (ROOT / "refs.tex").read_text(encoding="utf-8")
    bibitems = re.findall(r"\\bibitem\{ref(\d+)\}", refs_tex)
    if bibitems != [str(i) for i in range(1, 20)]:
        errors.append(f"bibliography order {bibitems}")
    for needle in ["Rachith Aiyappa", "Li Ma", "Weishuo Ma", "Tao Zhou"]:
        if needle not in refs_tex:
            errors.append(f"missing reference author {needle}")

    leftover_patterns = [r"\{\{TABLE:", r"\{\{FIGURE:", r"^# ", r"```"]
    generated = [ROOT / "report.tex", ROOT / "refs.tex", *(ROOT / "sections").glob("*.tex"), *(ROOT / "tables").glob("*.tex")]
    for path in generated:
        text = path.read_text(encoding="utf-8")
        for pat in leftover_patterns:
            if re.search(pat, text, flags=re.M):
                errors.append(f"{path.name} still contains {pat}")

    report = (ROOT / "report.tex").read_text(encoding="utf-8")
    if r"\section*{参考文献}" in report:
        errors.append("duplicate references heading remains in report.tex")
    if r"\addcontentsline{toc}{section}{参考文献}" not in report:
        errors.append("references TOC entry is missing")

    pdf = ROOT / "report.pdf"
    log = ROOT / "report.log"
    if pdf.exists() and log.exists():
        log_text = log.read_text(encoding="utf-8", errors="ignore")
        pages = re.search(r"Output written on report\.xdv \((\d+) pages", log_text)
        print(f"pdf_pages={pages.group(1) if pages else 'unknown'}")
        if re.search(r"undefined references|Citation .* undefined|Reference .* undefined", log_text, flags=re.I):
            errors.append("log contains undefined references")
        if "multiply defined" in log_text.lower():
            errors.append("log contains multiply defined labels")
        if "Missing character" in log_text:
            errors.append("log contains missing characters")
        if "Overfull \\hbox" in log_text or "Overfull \\vbox" in log_text:
            errors.append("log contains overfull boxes")
    else:
        errors.append("report.pdf or report.log is missing")

    print(f"tables={len(TABLE_IDS)} data_rows={data_rows} figures={len(fig_marks)} math={math_blocks} cites={len(md_cites)} refs=19")
    if errors:
        print("CHECK FAILED")
        for item in errors:
            print(" -", item)
        return 1
    print("CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
