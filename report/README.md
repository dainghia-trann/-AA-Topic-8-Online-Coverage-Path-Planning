# Topic 8 report (draft)

LaTeX source of the course report "Online Coverage Path Planning in Unknown Environments".

## Files

- `main.tex` – preamble, title page, abstract, includes all sections
- `sections/` – one file per section (01 introduction ... 07 conclusion, appendix)
- `references.bib` – bibliography (natbib + plainnat)
- `figures/` – architecture diagram and preliminary example runs copied from OCCP_Grid

## Compile

```
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Overleaf: upload the whole folder and compile `main.tex` with pdfLaTeX.

## Placeholders

- Red `[TODO: ...]` text and red `--` table cells mark content that is not ready yet.
- Section 5 describes the experiment plan (E1–E10). No experimental results are in the report yet;
  the only numbers are single preliminary runs, labelled as such in Section 5.4.
- Title page: member names, student IDs, university.
- Bibliography entries with a `note = {check ...}` field must be verified (they print the note).
- The MovingAI reference (`sturtevant2012benchmarks`) is in the .bib file but not cited yet.
