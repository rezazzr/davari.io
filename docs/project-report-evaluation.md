# Project reports: conversion and evaluation

This is the source conversion record. For the subsequent editorial work, see
the [42-item before and after report](./report-readability-changes.md).

All eight **Report** buttons on [Projects](http://127.0.0.1:3000/projects) open
local Markdown articles. The GitHub buttons still open the original code repositories.
The article headers contain **All projects**, without a personal byline or source-file
link. The three original PDFs are kept byte-for-byte in the
[repository archive](./source-reports/), not published as site assets.

## PDF reports

| Article in the local preview | Markdown | PDF pages | Figures | Data tables | Numbered equations | Pseudocode | Bibliography |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| [Variational Auto Encoders](http://127.0.0.1:3000/projects/variational-auto-encoders) | [Source](../src/content/reports/variational-auto-encoders.md) | 10 | 6 | 1 | 2 | None | 3 entries |
| [Reproducing ADAM and Beyond](http://127.0.0.1:3000/projects/adam-convergence) | [Source](../src/content/reports/adam-convergence.md) | 5 | 2 | 1 | 1 | ADAM and AMSGRAD | 1 entry for the reproduced paper |
| [Reinforcement Learning for Sports: Cricket](http://127.0.0.1:3000/projects/reinforcement-learning-cricket) | [Source](../src/content/reports/reinforcement-learning-cricket.md) | 11 | 8 | 2 | 6 | Actor-critic | 5 entries |

## Notebook reports

| Article in the local preview | Markdown | Audited notebook revision | Cells (prose / code) | Saved text outputs | Figures |
| --- | --- | --- | ---: | ---: | ---: |
| [Successor representation](http://127.0.0.1:3000/projects/successor-representation) | [Source](../src/content/reports/successor-representation.md) | [GVF_SR](https://github.com/rezazzr/GVF_SR_reinforcement_learning/blob/b823e90453b27382f4fc34afaf2f696d7c1cd8d4/GVF_SR.ipynb) | 29 / 23 | 9 | 28 |
| [Policy gradient methods](http://127.0.0.1:3000/projects/policy-gradient-methods) | [Source](../src/content/reports/policy-gradient-methods.md) | [Policy gradients](https://github.com/rezazzr/policy_gradient_reinforcement_learning/blob/3a542e48f6193edf222bada4783668931ceecf16/policy_gradient_traces.ipynb) | 16 / 14 | 3 | 30 |
| [Neural Turing Machines](http://127.0.0.1:3000/projects/neural-turing-machines) | [Source](../src/content/reports/neural-turing-machines.md) | [NTM experiments](https://github.com/rezazzr/neural-turing-machines/blob/e2f2febb316adc3d7ad0394ee2204f9b95a6d8ee/Neural_Turing_Machines_Reports_and_Discussion.ipynb) | 20 / 9 | 0 | 7 |
| [Function approximation](http://127.0.0.1:3000/projects/kernel-based-reinforcement-learning) | [Source](../src/content/reports/kernel-based-reinforcement-learning.md) | [Kernel-based RL](https://github.com/rezazzr/kernel_based_reinforcement_learning/blob/f060f7f8c1139f07a22caca68aaef7e2feb0df5a/kbrl.ipynb) | 20 / 15 | 3 | 2 |
| [Road crossing aid](http://127.0.0.1:3000/projects/road-crossing-aid) | [Source](../src/content/reports/road-crossing-aid.md) | [Visual alignment experiment](https://github.com/rezazzr/Road-Crossing-Aid-For-The-Visually-Impaired/blob/4533c9dbf4fc3b5345271428f60220ec304d172f/Visually_Impaired_Road_Crossing_Aid.ipynb) | 19 / 16 | 13 | 13 |

These are static transcriptions, not fresh experiment runs. All 77 code cells
and 28 standalone text outputs were compared with the text rendered in the browser.
The 80 saved image outputs were compared in notebook order. The plain-text fallback
for an image is not a second output. ANSI terminal colors and outer blank lines are
not content. A separate comparison found all 502 ordinary prose spans examined
from the five notebooks, excluding headings, math, citations and layout markup.
The 16 future-occupancy plots mirror the 4×4 FrozenLake grid, one plot per starting
position, with links to the full-size images. The NTM hyperparameter table is
transposed so that the three models can be compared on a phone.

## What changed in translation

- The text is selectable and searchable. Section order, wording, figure and table
  numbers, panel labels, mathematical notation, citations and reported results are
  preserved. Page breaks, running page numbers and dotted print contents lists are not.
  Figures and tables sit beside the passage that discusses them instead of interrupting
  a sentence at a page break.
- The table of contents, section references, figure references, table references,
  equation references and scholarly citations are links. Bibliographies use the blog's
  numbered paragraphs, linked titles and publication details. Inline author/year
  citations lead to the work itself. The cricket collaborators are acknowledged in
  the article and the ADAM paper authors are credited in References. Contact details
  and student numbers remain only in the originals.
- Algorithms were transcribed, not executed or corrected. For example, both ADAM
  loop guards still read `t ≤ 0`; the web list numbers every AMSGRAD line rather
  than every second line. The final VAE equation still reads `bbp`, and cricket
  Figure 2 retains its printed `Q(|lambda)` caption. This is a fidelity review,
  not a validation of the research results.

## Source and content checks

These are the exact inputs used for comparison:

| Original PDF (pinned revision) | SHA-256 of PDF |
| --- | --- |
| [VAE](https://github.com/rezazzr/variational-auto-encoders/blob/cfb3987b237c371aa68010f14ad8b2080befbaf9/Experimenting_With_Variational_Auto_Encoders.pdf) | `0cb292121b807ac912acb0cb778a8fd3002ee41c83d6e0ff0e563fd5bc92f8f0` |
| [ADAM](https://github.com/rezazzr/Reproducing-Convergence-of-ADAM-and-Beyond/blob/1d556a945fa5113ecf2d581b82b2ad42f1c8eab5/Reproducing_On_The_Convergence_of_ADAM_and_Beyond.pdf) | `d7cc38e46e88537a23b9e1c845de1b4aa40cd75f9f9ca2ea48e1f5ce7fc5c150` |
| [Cricket](https://github.com/rezazzr/AI-in-Sports-Cricket/blob/e425771a274e285c2c2d0a6d1c2ea8b607f98c04/reinforcement-learning-sports.pdf) | `929a41a8746b0bb9f0c9c46de27f0febb45603d6681a08377cc376a934034a31` |

Poppler's layout-preserving text extraction was checked against rendered PDF pages.
A second pass used MuPDF's structured text: each eligible line/ordinary-font run
containing a word was looked up in the exported article, excluding the web TOC.
The comparison folded case and ligatures and ignored spacing and punctuation so
print hyphenation would not produce false differences. Print-only contents leaders,
page numbers, contact lines and math fonts were not treated as prose.
The initial transcription matched **229/229 VAE, 170/170 ADAM and 440/440 cricket
runs** before the requested byline and bibliography restyling. This was a check
for missing or changed prose, not a byte-for-byte comparison of two layouts.
The non-prose material was checked separately:

| Report | PDF pages | What was compared |
| --- | --- | --- |
| VAE | 1–3 | Title, author, contents destinations, architecture diagram and citation, training sample sizes, learning rate, batch size and epochs. |
| | 4–5 | Three up-sampling methods, four deconvolution steps, Figure 2 panel order and caption, and the continuation of the arithmetic discussion. |
| | 6–7 | Vanilla versus five-sample IWAE, red arrows, all three loss panels, Burda citation, and latent-space discussion. |
| | 8–9 | Three before/after rows, both interpolation formulas and the red circles. Checked the importance-sampling expression, `K = 2000`, the log base, denominator, result `2.51` and equation numbers against the typeset page. |
| | 10 | All three author/year references, titles and arXiv identifiers. |
| ADAM | 1–2 | Original-paper credits, course note, optimization-method list, projection notation and all nine ADAM lines. |
| | 3 | All eleven AMSGRAD lines including the maximum, hats, indices and annotation; the three experiment cases; both branches, signs and probability of equation (1). |
| | 4 | Every cell of the four-row hyperparameter table, including the square-root learning-rate schedules; architecture, MNIST and VAE sections and start of discussion. |
| | 5 | All four loss panels with labels/legends and the remainder of the discussion, including qualifications about convergence. |
| Cricket | 1–2 | Credits, abstract, rules, the two teams' states and rewards, all four action probabilities in Figure 1 and the start of the learning methods. |
| | 3–4 | Eligibility-trace cases, primed states/actions, expectations and inequalities, all lines of the boxed double-Q and weighted-double-Q updates, and the second agent's state space. |
| | 5–6 | Four feature vectors, actor and critic gradients, all 15 pseudocode lines and their indentation, kernel and value-update equations (4)–(6), matrix dimensions and start of results. |
| | 7–8 | Both parameter tables, all entries, Figures 2–4, plot legends and baselines; the 46.25% and 12.5% results. |
| | 9–10 | Three kernel results, sample size, discount factor, achievable and unachievable target scores, Figures 5–7 and the discussion continued across the page break. |
| | 11 | Figure 8, both agents' limitations and proposed improvements, and all five bibliography entries. |

## Image quality

There are **96 figure placements and 94 unique native WebPs** in the
[report image directory](../public/assets/img/reports/). None is a page screenshot.
The architecture diagram occurs in two PDFs; the road-crossing notebook repeats one
observation. Both repetitions are retained in the articles without duplicating files.
Each native WebP matched every decoded pixel in the corresponding PDF image object
(independently extracted with MuPDF) or base64 notebook output.

| Report | Native dimensions in figure-number order (pixels) | Result |
| --- | --- | --- |
| VAE | 584×178, 1134×378, 2125×444, 1530×406, 2834×1417, 2834×850 | All six full-size WebPs match the original JPEG pixels. |
| ADAM | 584×178, 1134×850 | Both match. Figure 1 shares the VAE asset but retains its own caption. |
| Cricket | 677×221, 1187×411, 1301×674, 528×359, 1800×1201, 495×344, 495×344, 495×344 | All eight match. The five PDF soft masks are fully opaque. |

Figures are centered, use the blog's 600 CSS-pixel cap and never exceed their
native width. Every image has explicit dimensions, alt text and lazy loading.
Large figures have smaller WebP candidates for normal and high-density screens;
clicking opens the lossless native image. Plot and interpolation previews match
the resized source pixels exactly. The other photographic previews measured at
least 42 dB PSNR against the equivalent resize. For VAE, the six default images
total **215,870 bytes**, down from **2,624,920 bytes** for the previously served
JPEGs (92% less). This compares image bytes, not a simulated page-load time.

[![Side-by-side comparison of three original PDF figures and their actual browser rendering](./project-report-comparison.webp)](./project-report-comparison.webp)

## Browser and build checks

- The production static export and targeted ESLint passed. All eight Report
  buttons were followed in Chromium; all eight articles have sitemap entries and
  stay out of the blog feed. Unknown report URLs and the PDF archive path return 404.
- Compared all eight articles with the blog at **1920, 768, 390 and 320 CSS pixels**,
  including light and dark themes. At 1920 pixels, the report and blog text both
  span 1568 pixels; the old report cap was 896. All 96 figures were checked for
  centering, aspect ratio, valid WebP loading and a native-resolution destination.
- The VAE section 4 equation used to be two pixels wider than its scrolling
  container even on desktop. The container is gone. Equations wrap between
  mathematical terms; the long cricket updates retain their steps and numbers.
  Across all 32 report/width combinations, there was no page-level horizontal
  scrolling, no horizontally scrolling equation or code block, no overlapping
  equation numbers, and no KaTeX errors in the 607 math expressions.
- All 173 local fragment links resolved, including 123 TOC entries. All 28
  bibliography entries have numbered labels and linked titles. External titles
  were checked against publisher pages, paper identifiers or bibliographic records
  where publishers limit automated access. No local resource failures or
  uncaught page errors were seen in the final browser pass.
- The exported articles highlight all 77 Python cells, the cricket pseudocode, the
  two typeset ADAM algorithms and the blog's BibTeX citation. Saved output and
  prose examples remain plain. Compared with the unhighlighted pages, the code
  text, indentation, math markup and TOC targets were unchanged. Sampled token
  colors exceeded 6:1 contrast in both themes.

To repeat the visual inspection, [open Projects locally](http://127.0.0.1:3000/projects).
To restart the static preview, use the [build and preview commands](../README.md#build--deploy).
