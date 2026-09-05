# AI Usage Card sources

The three cards already committed as PDFs (2, 4, 6) are **AI Usage Card v1.0**
and were produced with LaTeX. These sources produce the two cards owned by
Mahmoud Abdellahi in the same format:

| Source | Output to place in `AI_Usage_Cards/` |
|---|---|
| `3_Quora_Paraphrase_Detection_QQP.tex` | `3_Quora_Paraphrase_Detection_(QQP).pdf` |
| `7_Multitask_Classification.tex` | `7_Multitask_Classification.pdf` |

The output filenames must match the links in the top-level `README.md`. Note
that card 3 gains parentheses when renamed; LaTeX is easier to run on a
filename without them.

## Building

Upload this whole `src/` folder to Overleaf (or any TeX Live installation) and
compile each `.tex` with **pdfLaTeX**. Both files use
`ai-usage-card-v1.sty` from this folder.

```bash
pdflatex 3_Quora_Paraphrase_Detection_QQP.tex
pdflatex 7_Multitask_Classification.tex
```

Required packages, all present in a standard TeX Live and on Overleaf:
`tcolorbox`, `xcolor`, `array`, `longtable`, `ragged2e`, `qrcode`, `hyperref`,
`geometry`. If `qrcode` is unavailable, delete the `\qrcode[...]{...}` line in
`ai-usage-card-v1.sty`; nothing else depends on it.

## Why a local `.sty`

The package shipped with the project, `ai-usage-card.sty`, is **v2.6**, which
drops the Ideation, Methodology, Experiments, Presentation and Data sections.
Cards 2, 4 and 6 already in this repository are v1.0 and report all of them, so
`ai-usage-card-v1.sty` keeps the v1.0 section set and all seven group cards
report the same categories.

## Upstream templates

`upstream/` holds the two files supplied with the project, kept for reference:

| File | What it is |
|---|---|
| `ai-usage-card.sty` | the official AI Usage Card LaTeX package, **v2.6** |
| `ai-usage-card.docx` | the blank AI Usage Card **v1.0** questionnaire |

Neither is used by the builds above; `ai-usage-card-v1.sty` in this folder is.

## Filling the web questionnaire instead

`card-content.md` holds every field value for both cards as plain text. Paste
those into the questionnaire at <https://ai-cards.org> if you would rather
generate the PDFs there.
