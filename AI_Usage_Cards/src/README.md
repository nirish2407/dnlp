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

Both PDFs are built and committed; this folder is only needed to change them.

## Rebuilding

Run pdfLaTeX **twice** in this folder (the second pass settles the `longtable`
column widths), then copy the results up one level under the names in the table
above. Any TeX Live installation or Overleaf works; the committed PDFs were
built with pdfTeX 1.40.29 / TeX Live 2026, the same version that produced the
other cards in this folder.

```bash
for f in 3_Quora_Paraphrase_Detection_QQP 7_Multitask_Classification; do
  pdflatex -interaction=nonstopmode "$f.tex"
  pdflatex -interaction=nonstopmode "$f.tex"
done
cp 3_Quora_Paraphrase_Detection_QQP.pdf "../3_Quora_Paraphrase_Detection_(QQP).pdf"
cp 7_Multitask_Classification.pdf ../7_Multitask_Classification.pdf
```

Beyond a minimal TeX Live, these need installing: `tcolorbox`, `pgf`,
`environ`, `trimspaces`, `pdfcol`, `tikzfill`, `listings`, `listingsutf8`,
`qrcode`, `ragged2e`, `everysel`.

## Why a local `.sty`

The package shipped with the project, `ai-usage-card.sty`, is **v2.6**, which
drops the Ideation, Methodology, Experiments, Presentation and Data sections.
Cards 2, 4 and 6 already in this repository are v1.0 and report all of them, so
`ai-usage-card-v1.sty` keeps the v1.0 section set and all seven group cards
report the same categories.

The v1.0 cards were produced by the generator at <https://ai-cards.org>, which
publishes no `.sty`, so this one reproduces their layout. It was matched
against `4_Bart_Paraphrase_Type_Detection.pdf` on every property measurable
from the file:

| Property | Cards 2, 4, 6 | Cards 3, 7 |
|---|---|---|
| Page size | US Letter, 612x792 | US Letter, 612x792 |
| Base font size | 10pt | 10pt |
| Type sizes in use | 7.97 / 9.96 / 11.96 pt | 7.97 / 9.96 / 11.96 pt |
| Accent colour | `#3389F8` | `#3389F8` |
| Fonts | CMSS, CMSSBX, CMTT, CMR | CMSS, CMSSBX, CMTT, CMR |
| Footer | version, URL, export formats | version, URL, export formats |
| Pages | 3 | 3 |

One deliberate difference: the box header on cards 2, 4 and 6 reads "AI Usage
Card for Project", the generator's unfilled placeholder. Cards 3 and 7 name
their task instead.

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
