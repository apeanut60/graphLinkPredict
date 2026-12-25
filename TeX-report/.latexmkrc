# 本机 Device Guard 拦截了 xdvipdfmx，XeLaTeX 无法生成 PDF。
# 因此改用 pdfLaTeX；模板已改为在非 XeTeX 下跳过 fontspec。
$pdf_mode = 1;
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$bibtex_use = 2;
$max_repeat = 5;
