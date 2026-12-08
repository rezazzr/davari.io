# Lecture tools

Python tools that turn the Beamer tutorial decks in
[`docs/source-slides/`](../../docs/source-slides/) into the interactive lecture pages at
`/teaching/<course>/lecture-<n>`. The decks are kept in the repository as source material
only: they are not published, and the site does not link to them.

The journey has three stages:

1. **Extract.** Read every overlay page of the PDF with PyMuPDF and rebuild the slides as
   data in `build/<course>/<lecture>/deck.json`. Overlay pages become reveal steps, and
   embedded images become WebP figures.
2. **Draft.** Write that data as Markdown with a few lecture directives, in
   [`src/content/lectures/`](../../src/content/lectures/).
3. **Curate and check.** Compare each page with its slides, fix what the heuristics
   missed and correct the slides' typos and mistakes, then run the fidelity check and the
   page tests.

The site renders the Markdown with the same KaTeX and syntax highlighting as the blog and
project reports. Lecture order, titles and summaries live in
[`src/data/courses.ts`](../../src/data/courses.ts). [`manifest.toml`](./manifest.toml)
maps each lecture to its deck.

## Setup

The tools need [uv](https://docs.astral.sh/uv/). Run every command from the repository
root:

```bash
uv run --project tools/lectures lectures list
```

The first run creates `tools/lectures/.venv`. Generated files go to
`tools/lectures/build/`, which git ignores.

## Commands

Targets are a course (`comp335`), a lecture (`comp335/lecture-2` or `comp335/2`), or
nothing for every lecture.

| Command | What it does |
| --- | --- |
| `lectures extract [targets]` | Extracts decks into `build/<course>/<lecture>/deck.json` and `figures/`. |
| `lectures draft [targets]` | Writes a Markdown page for each lecture that has none yet, and publishes its figures to `public/assets/img/lectures/`. A curated page is never overwritten: the new draft goes to `build/<course>/<lecture>/draft.md` for comparison. Add `--force` to replace the page, or `--stdout` to print the draft. |
| `lectures figures [targets]` | Publishes the figures that the curated pages use. |
| `lectures check [targets]` | Compares the words and numbers on each page with its deck, after applying the page's [corrections](#corrections), and lists anything missing. `--verbose` also lists words found only on the page, and `--strict` exits with an error. |
| `lectures preview [targets]` | Renders contact sheets of every frame into `build/<course>/<lecture>/preview/`. `--overlays` adds one strip per frame with all of its reveal steps, and `--frames 4,7` limits the output. |

Extraction is cached. A change to the PDF or to the extractor code invalidates the cache.

## Adding or updating a lecture

1. Put the PDF in `docs/source-slides/<course>/` and list it in `manifest.toml`.
2. Add the lecture to `src/data/courses.ts` with a short title and summary.
3. Run `lectures draft <course>/<n>` and `lectures preview <course>/<n> --overlays`.
4. Curate the page against the previews, following the conventions below.
5. Run `lectures check <course>/<n>` and `npm run test:lectures`.

## How the extractor reads a slide

- Pages that share a page label are overlays of one frame. The page on which each glyph
  first appears becomes its reveal step, so the order of the original presentation is
  kept. A frame whose layout moves between overlays is matched line by line instead.
- The theme's header, footer, navigation symbols and repeated logo are dropped, along
  with the title, outline and "Contents of the section" frames. The author's name is
  only in that chrome, so it never reaches the page.
- Fonts separate prose from mathematics. Rules recover overlines (set complements),
  fraction bars and radicals, while underlines under links are left alone. Baseline offsets
  recover superscripts and subscripts, including nested ones such as `0^{2^n}`, and glyphs
  centred over a large operator become its limits. Accent glyphs become `\hat` and its
  relatives, `\not` slashes become negated relations such as `\neq`, and glyphs from the math
  extension font get their names from MuPDF's trace device.
- Coloured block title bars become blocks. Problems, questions and examples become
  `:::problem`, and solutions become `:::solution`. Lines that a slide reveals one at a
  time after an example become that example's solution.
- Clipped bullet shadings and the white numbers on enumerate balls become lists. Formulas
  centred under a list item stay in that item. Grey listing bars become code fences with
  the original column spacing, blank lines and indentation.
- Grids of rules become tables. Images are exported with their transparency, along
  with any "Figure:" caption and link.

## Lecture Markdown

Lecture pages use [remark-directive](https://github.com/remarkjs/remark-directive)
syntax. Containers can nest, with more colons on the outer fence.

| Markup | Renders as |
| --- | --- |
| `:::problem[Example 1]` … `:::` | A problem card. Without a label it is titled "Problem". |
| `:::problem[Example]{#name}` | A card with a stable anchor, for in-page links such as `[the example above](#name)`. `:::block` takes one too. |
| `:::solution[Title]` … `:::` | A solution that stays collapsed until the reader opens it. |
| `:::block[Definition]` … `:::` | Any other titled Beamer block, such as a definition, theorem or note. |
| `:::steps` … `:::` | Content revealed one step at a time, with Back, Next step and Show all controls. |
| `::step` (own line) | Inside `:::steps`, the next block starts a new step. |
| `:step` | Inside `:::steps`, at the start of a list item or table row, starts a new step there. Inside a line, it reveals the rest of that line as a new step. |
| ```` ```python steps="2,4-6" ```` | A code block whose listed lines each start a new step, such as a REPL session. It gets its own controls when it is not inside `:::steps`. |
| ```` ```python mark="4-5,7" ```` | A code block with a box around each listed range of lines, starting at the range's least indented column, like the boxes that slides draw around a scope. Marked code scrolls instead of wrapping, so its columns stay aligned. |
| `:answer[...]` or `:::answer` | An answer hidden behind a "Show answer" button. |
| `:::aside` … `:::` | Footnotes and side remarks in smaller type. |
| `::figure[Caption]{src="..." width=... height=... alt="..." href="..."}` | A slide figure. Captioned figures open in the zoomable figure viewer. `width` and `height` are the display size. |
| `:::figures` … `:::` | A row of small figures, such as logos. |

Everything works without JavaScript and in print: steps and answers are visible, and
solutions are native disclosure widgets. The "Show all solutions" button opens every
solution, answer and step on the page.

## Curation conventions

Stay true to the slides. Keep their wording, tone and jokes, correct their typos and clear
mistakes as described under [Corrections](#corrections), and do not add explanations or
solutions that the slides do not contain.

- Use overlays where they teach: keep steps in solutions and in REPL sessions, and use
  `:answer[...]` where a slide reveals the answer after a prompt. Show bullets that only
  appeared one at a time during the talk as a plain list.
- Put a problem's solutions directly below it. A frame titled "Solution: Question 5 Part
  (1)" becomes `:::solution[Solution: Part (1)]` under Question 5.
- Write headings as plain text, without math, so the table of contents can list them.
- A page has no slide numbers, so a reference such as "slide 5" or "the previous slide"
  becomes a link to the card it means, using an anchor on that card, or plain "above".
  Record the changed words as corrections. The page tests check that every in-page link
  has its anchor.
- Give each figure alt text that describes what the slide shows.
- Check the math against the slide preview. Alignment in derivations, enlarged
  delimiters and formulas that belong inside a list item are the usual places to look.

## Corrections

Pages fix the slides' spelling and grammar slips, duplicated words and clear mistakes in
the mathematics, such as a wrong sign, a missing set brace or a relation that contradicts
the next line. Every correction that changes, adds or removes a word or number is listed
in the page's front matter, in the order it should be applied:

```yaml
---
corrections:
  - 'Defenition → Definition'
  - 'Strictly Increasing: f is increasing → Strictly Increasing: f is strictly increasing'
  - 'Hence, $n^2 + 1 = 2k + 1$ → Hence, $n^2 = 2k - 1$'
---
```

Each entry reads `slide wording → page wording` (`->` also works). Use single quotes, which
keep LaTeX backslashes as they are, and write a quote inside an entry as `''`. The check
reduces both sides to the word and number tokens that it compares, so case, punctuation,
Markdown and LaTeX commands do not matter, and replaces every occurrence of the left side
in the deck's text before it compares the page. Include enough neighbouring words to make an entry match
only the intended place. An entry whose left side is not in the deck fails the check, so
the list stays accurate. Corrections that only change punctuation, spacing or formatting
do not need an entry.

The site ignores the front matter. A figure with a mistake, such as a duplicated state
name or a missing start arrow, is fixed in a copy named `figure-NN-corrected.webp`. The
name records that the image differs from the slide, and `lectures figures` never
overwrites it. Delete the original from `public/` once no page uses it.
