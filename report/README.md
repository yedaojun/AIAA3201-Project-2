# Project 2 report

[The compiled report](main.pdf) uses the CVPR author kit, with English text and
figures. It covers RGB template subtraction, the official AnomalyDINO baseline,
and the final multi-scale DINOv2 and AnyUp detector. Results include all four
reference counts on the six development categories and a frozen four-shot
comparison on six held-out categories of VisA.

- main.tex contains the document root and the method pipeline figure.
- final_method.tex and final_results.tex contain the final method and results.
- tables/ and figures/ contain the exact inputs to the current PDF.
- evidence/ contains compact result records and the matched timing measurements.

Build from this directory with tectonic main.tex or with the standard
pdflatex, bibtex, pdflatex, pdflatex sequence. The paper builds from the supplied
figures and tables without VisA or model weights.
