#!/usr/bin/env python3
"""Convert the Markdown final draft into the delivery LaTeX project."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
MD_PATH = REPO / "review" / "社交网络链路预测中的方法比较研究_润色定稿.md"

TABLE_IDS = [
    "1", "2a", "2b", "3", "4a", "4b", "5", "6", "7a", "7b", "8", "9",
    "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "A11", "A12", "A13",
]
FIGURES = {
    "pic/auc_within_between_contribution.png": ("fig:decomp", "auc_within_between_contribution.pdf"),
    "pic/negative_sampling_comparison.png": ("fig:degree", "negative_sampling_comparison.pdf"),
    "pic/hard_negative_comparison.png": ("fig:hard", "hard_negative_comparison.pdf"),
    "pic/embedding_incremental_gain.png": ("fig:fusion", "embedding_incremental_gain.pdf"),
    "pic/ocn_factorial_ablation.png": ("fig:ocn", "ocn_factorial_ablation.pdf"),
}
FIG_NUM_TO_LABEL = {
    "1": "fig:decomp",
    "2": "fig:degree",
    "3": "fig:hard",
    "4": "fig:fusion",
    "5": "fig:ocn",
}
WIDE_TEXT_TABLES = {"1", "2b", "A1"}
TABLE1_WRAPS = {
    "启发式特征组合（监督学习）": r"启发式特征组合\linebreak{}（监督学习）",
    "邻接矩阵的低秩近似或随机游走共现": r"邻接矩阵的低秩近似\linebreak{}或随机游走共现",
    "同一图卷积编码器的输出": r"同一图卷积编码器\linebreak{}的输出",
    "线性图卷积与多层预测头": r"线性图卷积\linebreak{}与多层预测头",
    "GAE 节点表示与成对结构特征": r"GAE 节点表示\linebreak{}与成对结构特征",
    "节点表示与多阶邻域重叠": r"节点表示与多阶\linebreak{}邻域重叠",
    "路径长度与加权方式的影响": r"路径长度与加权方式\linebreak{}的影响",
    "联合使用三项指标的预测增益": r"联合使用三项指标\linebreak{}的预测增益",
    "两类节点表示的预测性能": r"两类节点表示\linebreak{}的预测性能",
    "内积与逻辑回归的评分差异": r"内积与逻辑回归\linebreak{}的评分差异",
    "结构特征对节点表示的补充作用": r"结构特征对节点表示\linebreak{}的补充作用",
}
MULTICOL_HEADERS = {
    "4a": [
        ("方法", 1),
        ("Facebook", 3),
        ("LastFM", 2),
    ],
    "5": [
        ("方法", 1),
        ("DC", 2),
        ("DM", 2),
    ],
    "6": [
        ("方法", 1),
        ("Hard-CN", 2),
        ("Hard-Path", 2),
    ],
    "7b": [
        ("测试条件", 1),
        ("加结构", 2),
        ("加表示", 2),
    ],
    "A12": [
        ("方法", 1),
        ("Facebook", 2),
        ("LastFM", 2),
    ],
}
SECOND_HEADER = {
    "4a": ["", "0", "1--2", r"\(\ge 3\)", "0", "1--2"],
    "5": ["", "Facebook", "LastFM", "Facebook", "LastFM"],
    "6": ["", "Facebook", "LastFM", "Facebook", "LastFM"],
    "7b": ["", "Facebook", "LastFM", "Facebook", "LastFM"],
    "A12": ["", "Standard", "Hard-CN", "Standard", "Hard-CN"],
}

CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
TABLE_MARK_RE = re.compile(r"`?\{\{TABLE:([A-Za-z0-9]+)\}\}`?")
FIG_MARK_RE = re.compile(r"`?\{\{FIGURE:([^}]+)\}\}`?")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
LIST_RE = re.compile(r"^(\d+)\.\s+(.*)$")
LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")


def escape_tex(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def convert_unicode_math(text: str) -> str:
    text = text.replace("D̃", r"\(\widetilde{D}\)")
    text = text.replace("A²", r"\(A^{2}\)")
    text = text.replace("10⁻⁵", r"\(10^{-5}\)")
    text = text.replace("dᵤ", r"\(d_u\)")
    text = text.replace("nᵢ⁺", r"\(n_i^{+}\)")
    text = text.replace("nⱼ⁻", r"\(n_j^{-}\)")
    text = text.replace("N⁺", r"\(N^{+}\)")
    text = text.replace("N⁻", r"\(N^{-}\)")
    text = text.replace("Aᵢⱼ", r"\(A_{ij}\)")
    text = text.replace("wᵢⱼ", r"\(w_{ij}\)")
    text = text.replace("wᵢᵢ", r"\(w_{ii}\)")
    text = text.replace("s⁺", r"\(s^{+}\)")
    text = text.replace("s⁻", r"\(s^{-}\)")
    text = text.replace("Ω", r"\(\Omega\)")
    text = text.replace("𝒞", r"\(\mathcal{C}\)")
    text = text.replace("≥", r"\(\ge\)")
    text = text.replace("≠", r"\(\ne\)")
    text = text.replace("±", r"\(\pm\)")
    text = text.replace("−", "-")
    text = text.replace("–", "--")
    text = text.replace("∶", ":")
    return text


def convert_inline(text: str) -> str:
    text = convert_unicode_math(text)
    holders: list[str] = []

    def hold(value: str) -> str:
        holders.append(value)
        return f"@@HOLD{len(holders) - 1}@@"

    def hold_math(match: re.Match[str]) -> str:
        return hold(match.group(0))

    text = re.sub(r"\\\(.*?\\\)", hold_math, text)

    def hold_link(match: re.Match[str]) -> str:
        label = escape_tex(match.group(1))
        url = match.group(2).replace("%", r"\%")
        return hold(rf"\href{{{url}}}{{{label}}}")

    text = LINK_RE.sub(hold_link, text)

    def hold_cite(match: re.Match[str]) -> str:
        nums = [n.strip() for n in match.group(1).split(",")]
        keys = ",".join(f"ref{n}" for n in nums)
        return hold(rf"\cite{{{keys}}}")

    text = CITE_RE.sub(hold_cite, text)

    def hold_fig(match: re.Match[str]) -> str:
        label = FIG_NUM_TO_LABEL[match.group(1)]
        return hold(rf"图~\ref{{{label}}}")

    text = re.sub(r"图\s*([1-5])", hold_fig, text)

    def hold_table_range(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        return hold(rf"表~\ref{{tab:{left}}}--\ref{{tab:{right}}}")

    text = re.sub(r"表\s*(A?\d+[ab]?)\s*(?:--|–|-)\s*(A?\d+[ab]?)", hold_table_range, text)

    def hold_table(match: re.Match[str]) -> str:
        return hold(rf"表~\ref{{tab:{match.group(1)}}}")

    text = re.sub(r"表\s*(A?\d+[ab]?)", hold_table, text)

    def hold_bold(match: re.Match[str]) -> str:
        inner = convert_inline_plain(match.group(1))
        return hold(rf"\textbf{{{inner}}}")

    # Bold may still contain citations already converted? citations already held.
    text = BOLD_RE.sub(lambda m: hold(r"\textbf{" + escape_tex(m.group(1)) + "}"), text)

    text = escape_tex(text)
    for i in range(len(holders) - 1, -1, -1):
        value = holders[i]
        text = text.replace(escape_tex(f"@@HOLD{i}@@"), value)
        text = text.replace(f"@@HOLD{i}@@", value)
    return text


def convert_inline_plain(text: str) -> str:
    return escape_tex(convert_unicode_math(text))


def parse_md_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    rows = []
    for line in lines:
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        raise ValueError("table is incomplete")
    header = rows[0]
    body = [r for r in rows[1:] if not all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in r)]
    return header, body


def cell_to_tex(cell: str) -> str:
    cell = cell.strip()
    bold = cell.startswith("**") and cell.endswith("**")
    if bold:
        cell = cell[2:-2]
    cell = convert_unicode_math(cell)
    cell = cell.replace("±", r"\(\pm\)")
    # keep math already inserted
    holders: list[str] = []

    def hold(match: re.Match[str]) -> str:
        holders.append(match.group(0))
        return f"@@M{len(holders) - 1}@@"

    cell = re.sub(r"\\\(.*?\\\)", hold, cell)
    cell = escape_tex(cell)
    for i, value in enumerate(holders):
        cell = cell.replace(escape_tex(f"@@M{i}@@"), value)
        cell = cell.replace(f"@@M{i}@@", value)
    if bold:
        cell = rf"\textbf{{{cell}}}"
    return cell


def col_align(header: list[str], rows: list[list[str]], table_id: str) -> str:
    if table_id in WIDE_TEXT_TABLES:
        if table_id == "1":
            return (
                r">{\raggedright\arraybackslash}p{3.10cm}"
                r">{\raggedright\arraybackslash}p{3.20cm}"
                r">{\raggedright\arraybackslash}X"
                r">{\raggedright\arraybackslash}p{4.15cm}"
            )
        if table_id == "2b":
            return (
                r">{\raggedright\arraybackslash}p{3.55cm}"
                r">{\raggedright\arraybackslash}X"
                r">{\raggedright\arraybackslash}X"
            )
        return (
            r">{\raggedright\arraybackslash}p{2.35cm}"
            r">{\raggedright\arraybackslash}X"
            r">{\raggedright\arraybackslash}X"
        )
    aligns = ["l"]
    for idx in range(1, len(header)):
        aligns.append("c")
    return "".join(aligns)


def render_table(table_id: str, caption: str, header: list[str], rows: list[list[str]]) -> str:
    caption_tex = convert_inline(caption)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\renewcommand{{\thetable}}{{{table_id}}}",
        rf"\caption{{{caption_tex}}}",
        rf"\label{{tab:{table_id}}}",
    ]
    if table_id in WIDE_TEXT_TABLES:
        lines.append(r"\footnotesize" if table_id == "1" else r"\small")
        lines.append(r"\setlength{\tabcolsep}{3pt}")
        lines.append(rf"\begin{{tabularx}}{{\linewidth}}{{{col_align(header, rows, table_id)}}}")
    else:
        if len(header) >= 5 or table_id == "2a":
            lines.append(r"\small")
        if table_id == "2a":
            lines.append(r"\renewcommand{\arraystretch}{0.96}")
        lines.append(rf"\begin{{tabular}}{{{col_align(header, rows, table_id)}}}")
    lines.append(r"\toprule")
    if table_id in MULTICOL_HEADERS:
        top = []
        for title, span in MULTICOL_HEADERS[table_id]:
            if span == 1:
                top.append(title)
            else:
                top.append(rf"\multicolumn{{{span}}}{{c}}{{{title}}}")
        lines.append(" & ".join(top) + r" \\")
        lines.append(" & ".join(SECOND_HEADER[table_id]) + r" \\")
    else:
        lines.append(" & ".join(cell_to_tex(c) for c in header) + r" \\")
    lines.append(r"\midrule")
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"table {table_id} column mismatch: {row}")
        rendered = []
        for cell in row:
            tex_cell = cell_to_tex(cell)
            if table_id == "1" and cell in TABLE1_WRAPS:
                tex_cell = TABLE1_WRAPS[cell]
            rendered.append(tex_cell)
        lines.append(" & ".join(rendered) + r" \\")
    lines.append(r"\bottomrule")
    if table_id in WIDE_TEXT_TABLES:
        lines.append(r"\end{tabularx}")
    else:
        lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    return "\n".join(lines)


def strip_heading_number(title: str) -> str:
    title = re.sub(r"^附录\s*A\s*", "", title)
    title = re.sub(r"^A\.\d+\s*", "", title)
    title = re.sub(r"^\d+(?:\.\d+)*\s*", "", title)
    return title.strip()


def section_command(level: int, title: str, appendix: bool) -> str:
    clean = strip_heading_number(title)
    clean_tex = convert_inline(clean)
    if appendix and level == 1:
        return (
            r"\appendix" + "\n"
            r"\setcounter{section}{1}" + "\n"
            r"\renewcommand{\thesection}{A}" + "\n"
            r"\renewcommand{\thesubsection}{A.\arabic{subsection}}" + "\n"
            r"\phantomsection" + "\n"
            r"\section*{附录 A\quad 实验设置与补充结果}" + "\n"
            r"\addcontentsline{toc}{section}{\texorpdfstring{附录 A\quad 实验设置与补充结果}{附录 A 实验设置与补充结果}}" + "\n"
            r"\markboth{附录 A\quad 实验设置与补充结果}{附录 A\quad 实验设置与补充结果}" + "\n"
        )
    if level == 1:
        return rf"\section{{{clean_tex}}}" + "\n"
    if level == 2:
        return rf"\subsection{{{clean_tex}}}" + "\n"
    return rf"\subsubsection{{{clean_tex}}}" + "\n"


def parse_references(block: str) -> str:
    items = []
    for raw in block.strip().splitlines():
        raw = raw.strip()
        if not raw:
            continue
        m = re.match(r"\[(\d+)\]\s+(.*)$", raw)
        if not m:
            raise ValueError(f"bad reference line: {raw}")
        num, rest = m.group(1), m.group(2)
        rest = convert_unicode_math(rest)

        def link_sub(match: re.Match[str]) -> str:
            return rf"\href{{{match.group(2)}}}{{{escape_tex(match.group(1))}}}"

        # italic venues
        parts = []
        pos = 0
        for match in LINK_RE.finditer(rest):
            parts.append(("text", rest[pos:match.start()]))
            parts.append(("link", match.group(1), match.group(2)))
            pos = match.end()
        parts.append(("text", rest[pos:]))
        rendered = []
        for part in parts:
            if part[0] == "link":
                rendered.append(rf"\href{{{part[2]}}}{{{escape_tex(part[1])}}}")
            else:
                chunk = part[1]
                segs = []
                last = 0
                for im in ITALIC_RE.finditer(chunk):
                    segs.append(escape_tex(chunk[last:im.start()]))
                    segs.append(r"\emph{" + escape_tex(im.group(1)) + "}")
                    last = im.end()
                segs.append(escape_tex(chunk[last:]))
                rendered.append("".join(segs))
        items.append(rf"\bibitem{{ref{num}}} " + "".join(rendered))
    body = "\n\n".join(items)
    return (
        r"\begin{thebibliography}{99}" + "\n"
        + body + "\n"
        + r"\end{thebibliography}" + "\n"
    )


def convert() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()

    # cover metadata is taken from the instruction/draft header; body starts at 摘要
    start = next(i for i, line in enumerate(lines) if line.strip() == "# 摘要")
    lines = lines[start:]

    sections_dir = ROOT / "sections"
    tables_dir = ROOT / "tables"
    sections_dir.mkdir(exist_ok=True)
    tables_dir.mkdir(exist_ok=True)

    abstract_lines: list[str] = []
    keywords = ""
    body_chunks: list[tuple[str, list[str]]] = []
    current_name = None
    current_lines: list[str] = []
    refs_lines: list[str] = []
    appendix_mode = False
    in_refs = False
    in_abstract = True

    i = 0
    while i < len(lines):
        line = lines[i]
        heading = HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip()
            if title == "摘要":
                in_abstract = True
                i += 1
                continue
            if title == "参考文献":
                if current_name is not None:
                    body_chunks.append((current_name, current_lines))
                current_name = None
                current_lines = []
                in_abstract = False
                in_refs = True
                i += 1
                continue
            if title.startswith("附录"):
                in_refs = False
                appendix_mode = True
                if current_name is not None:
                    body_chunks.append((current_name, current_lines))
                current_name = "appendix"
                current_lines = [line]
                i += 1
                continue
            in_abstract = False
            in_refs = False
            if level == 1:
                if current_name is not None:
                    body_chunks.append((current_name, current_lines))
                sec_no = re.match(r"(\d+)", title)
                current_name = f"sec{sec_no.group(1)}" if sec_no else "secX"
                current_lines = [line]
            else:
                current_lines.append(line)
            i += 1
            continue

        if in_abstract:
            if line.startswith("**关键词**"):
                keywords = line.replace("**关键词**", "").strip()
            elif line.strip():
                abstract_lines.append(line.strip())
            i += 1
            continue
        if in_refs:
            refs_lines.append(line)
            i += 1
            continue
        current_lines.append(line)
        i += 1

    if current_name is not None:
        body_chunks.append((current_name, current_lines))

    table_count = 0
    fig_count = 0
    math_count = 0

    def emit_section(name: str, chunk: list[str], appendix: bool) -> str:
        nonlocal table_count, fig_count, math_count
        out: list[str] = []
        i = 0
        in_list = False
        while i < len(chunk):
            line = chunk[i]
            heading = HEADING_RE.match(line)
            if heading:
                if in_list:
                    out.append(r"\end{enumerate}")
                    out.append("")
                    in_list = False
                if appendix and len(heading.group(1)) == 2:
                    out.append(r"\FloatBarrier")
                    out.append("")
                out.append(section_command(len(heading.group(1)), heading.group(2), appendix and len(heading.group(1)) == 1))
                i += 1
                continue

            if line.strip().startswith("```math"):
                if in_list:
                    out.append(r"\end{enumerate}")
                    out.append("")
                    in_list = False
                math_lines = []
                i += 1
                while i < len(chunk) and not chunk[i].strip().startswith("```"):
                    math_lines.append(chunk[i])
                    i += 1
                math_count += 1
                math_body = "\n".join(math_lines).strip()
                if r"\mathcal C_{\mathrm{test}}" in math_body and r"\begin{aligned}" not in math_body:
                    out.append(r"\begin{equation}")
                    out.append(r"\begin{aligned}")
                    out.append(r"&\Omega=\{\{u,v\}:u,v\in V,\ u\ne v\},\quad P=E_{\mathrm{test}},\\")
                    out.append(r"&N\subseteq\Omega\setminus E,\quad \mathcal C_{\mathrm{test}}=P\cup N\subseteq\Omega\setminus E_{\mathrm{str}}.")
                    out.append(r"\end{aligned}")
                    out.append(r"\end{equation}")
                else:
                    out.append(r"\begin{equation}")
                    out.extend(math_lines)
                    out.append(r"\end{equation}")
                out.append("")
                i += 1
                continue

            table_title = None
            if line.startswith("**表 ") and line.endswith("**"):
                table_title = line[2:-2]
            if table_title:
                # consume blank lines, marker, blank, table
                j = i + 1
                while j < len(chunk) and not chunk[j].strip():
                    j += 1
                mark = TABLE_MARK_RE.fullmatch(chunk[j].strip())
                if not mark:
                    raise ValueError(f"table marker missing after {table_title}")
                table_id = mark.group(1)
                expected_title_id = table_title.split("　", 1)[0].replace("表 ", "").strip()
                if expected_title_id != table_id:
                    raise ValueError(f"table id mismatch: {expected_title_id} vs {table_id}")
                caption = table_title.split("　", 1)[1] if "　" in table_title else table_title
                j += 1
                while j < len(chunk) and not chunk[j].strip():
                    j += 1
                tbl_lines = []
                while j < len(chunk) and chunk[j].startswith("|"):
                    tbl_lines.append(chunk[j])
                    j += 1
                header, rows = parse_md_table(tbl_lines)
                tex = render_table(table_id, caption, header, rows)
                (tables_dir / f"tab-{table_id}.tex").write_text(tex, encoding="utf-8")
                if in_list:
                    out.append(r"\end{enumerate}")
                    out.append("")
                    in_list = False
                out.append(rf"\input{{tables/tab-{table_id}}}")
                if not appendix:
                    out.append(r"\FloatBarrier")
                out.append("")
                table_count += 1
                i = j
                continue

            fig_mark = FIG_MARK_RE.fullmatch(line.strip())
            if fig_mark:
                path = fig_mark.group(1)
                if path not in FIGURES:
                    raise ValueError(f"unknown figure {path}")
                label, filename = FIGURES[path]
                j = i + 1
                while j < len(chunk) and not chunk[j].strip():
                    j += 1
                cap_line = chunk[j].strip()
                if not cap_line.startswith("**图 "):
                    raise ValueError(f"figure caption missing after {path}")
                # caption may be one paragraph
                cap_text = cap_line
                # drop **图 n　 and keep the rest including following explanation in the same paragraph
                cap_text = re.sub(r"^\*\*图\s*[1-5]　", "", cap_text)
                cap_text = cap_text.replace("**", "", 1) if cap_text.startswith("**") else cap_text
                # The markdown is **图 1　标题。** 解释
                mcap = re.match(r"^\*\*图\s*[1-5]　(.+?)\*\*\s*(.*)$", chunk[j].strip())
                if not mcap:
                    raise ValueError(f"bad figure caption: {chunk[j]}")
                full_caption = (mcap.group(1) + mcap.group(2)).strip()
                if in_list:
                    out.append(r"\end{enumerate}")
                    out.append("")
                    in_list = False
                out.append(r"\begin{figure}[htbp]")
                out.append(r"\centering")
                out.append(rf"\includegraphics[width=0.98\linewidth]{{pic/{filename}}}")
                out.append(rf"\caption{{{convert_inline(full_caption)}}}")
                out.append(rf"\label{{{label}}}")
                out.append(r"\end{figure}")
                out.append(r"\FloatBarrier")
                out.append("")
                fig_count += 1
                i = j + 1
                continue

            list_match = LIST_RE.match(line)
            if list_match:
                if not in_list:
                    out.append(r"\begin{enumerate}")
                    in_list = True
                out.append(r"\item " + convert_inline(list_match.group(2)))
                i += 1
                continue
            if in_list and not line.strip():
                # keep list open across blank lines between items
                nxt = i + 1
                if nxt < len(chunk) and LIST_RE.match(chunk[nxt]):
                    i += 1
                    continue
                out.append(r"\end{enumerate}")
                out.append("")
                in_list = False
                i += 1
                continue
            if in_list:
                out.append(r"\end{enumerate}")
                out.append("")
                in_list = False

            if not line.strip():
                out.append("")
                i += 1
                continue

            # subsection barrier hints for dense result figures
            para = convert_inline(line.strip())
            out.append(para)
            out.append("")
            i += 1

        if in_list:
            out.append(r"\end{enumerate}")
            out.append("")
        return "\n".join(out).rstrip() + "\n"

    # write abstract
    abstract_tex = "\n\n".join(convert_inline(p) for p in abstract_lines)
    (sections_dir / "abstract.tex").write_text(
        "\\begin{abstract}\n" + abstract_tex + "\n\\end{abstract}\n\n"
        + r"\noindent\textbf{关键词}\quad " + convert_inline(keywords) + "\n",
        encoding="utf-8",
    )

    inputs = []
    for name, chunk in body_chunks:
        appendix = name == "appendix"
        tex = emit_section(name, chunk, appendix)
        if name == "sec6":
            tex = tex.replace(
                r"\subsection{邻域重叠和用户度数对方法排名的影响（H2）}",
                r"\FloatBarrier" + "\n" + r"\subsection{邻域重叠和用户度数对方法排名的影响（H2）}",
            )
            tex = tex.replace(
                r"\subsection{节点表示与显式结构特征的互补性（H3）}",
                r"\FloatBarrier" + "\n" + r"\subsection{节点表示与显式结构特征的互补性（H3）}",
            )
            tex = tex.replace(
                r"\subsection{节点表示、模型组件与负采样的对照实验}",
                r"\FloatBarrier" + "\n" + r"\subsection{节点表示、模型组件与负采样的对照实验}",
            )
        (sections_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        inputs.append(name)

    (ROOT / "refs.tex").write_text(parse_references("\n".join(refs_lines)), encoding="utf-8")

    print(f"tables={table_count} figures={fig_count} math={math_count} sections={inputs}")
    if table_count != 25 or fig_count != 5 or math_count != 13:
        raise SystemExit("object counts do not match the draft")
    return

    report = r"""% !TEX program = xelatex
\documentclass[coursedesign]{ahu_report}
\usepackage{array}
\usepackage{tabularx}
\usepackage{amssymb}
\usepackage{placeins}
\setbgopacity{0.4}
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{3}
\setlength{\emergencystretch}{2em}
\renewcommand{\theHtable}{\arabic{table}}

\title{社交网络链路预测中的方法比较研究}
\subtitle{启发式方法、图嵌入与图神经网络}
\course{机器学习课程报告}
\academy{大数据与统计学院}
\major{大数据技术与工程}
\grade{研一}
\stuid{W326221110、W326221130}
\name{高家旋、姚友涛}

\begin{document}
\makeahutitle
\tableofcontents
\newpage

\input{sections/abstract}

"""
    for name in inputs:
        if name == "appendix":
            continue
        report += rf"\input{{sections/{name}}}" + "\n"
    report += r"""
\FloatBarrier
\phantomsection
\addcontentsline{toc}{section}{参考文献}
\markboth{参考文献}{参考文献}
\input{refs}

\clearpage
\input{sections/appendix}

\end{document}
"""
    (ROOT / "report.tex").write_text(report, encoding="utf-8")

    print(f"tables={table_count} figures={fig_count} math={math_count} sections={inputs}")
    if table_count != 25 or fig_count != 5 or math_count != 13:
        raise SystemExit("object counts do not match the draft")


if __name__ == "__main__":
    convert()
