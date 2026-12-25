# 构建说明

正文最初来自仓库中的 Markdown 定稿，随后按核查指令在本目录修订。不要重新运行 `tools/md_to_tex.py`，否则会覆盖这些修订。本目录是独立交付工程，不改写 `TeX-report/` 旧稿。

在本目录执行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error report.tex
python3 tools/check_draft.py
```

出版图由 `analysis/phase3/figures_pub/plot_publication.py` 根据冻结数据生成，并复制到 `pic/`。原始实验图和数据保持不变。`tools/check_draft.py` 仍对照 Markdown 定稿核对表号、数据行和引文；表 A1 的文字已按核查结果更新，不再与定稿逐字比较。

编译使用 XeLaTeX。正文中文为仿宋，西文为 Times New Roman，标题为黑体。
