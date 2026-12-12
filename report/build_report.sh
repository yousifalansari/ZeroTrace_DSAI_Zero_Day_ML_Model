#!/usr/bin/env bash
# Rebuild the final report (PDF + Word) from results/final/. Run from the repository root or report/.
# Needs: the project venv, Tectonic (LaTeX) and pandoc.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
"$PY" scripts/summarize_final.py
cd report
tectonic --keep-intermediates main.tex
cp main.pdf DSAI310_Final_Report.pdf
"../$PY" build_docx.py
rm -f main.aux main.log main.out main.pdf main.toc main.lof main.lot _docx_render.pdf
echo "Report: report/DSAI310_Final_Report.pdf and report/DSAI310_Final_Report.docx"
