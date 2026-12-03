.PHONY: pdf clean

pdf:
	pdflatex -interaction=nonstopmode report.tex
	pdflatex -interaction=nonstopmode report.tex

clean:
	del /Q report.aux report.log report.out report.pdf report.toc report.bbl report.blg 2>NUL
