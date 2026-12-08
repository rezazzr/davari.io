# davari.io

Personal portfolio and blog site built with [Next.js](https://nextjs.org) and deployed to GitHub Pages.

## Tech Stack

- **Framework:** Next.js 15 with App Router
- **Styling:** Tailwind CSS 4
- **Content:** MDX for blog posts
- **Markup:** Markdown + LaTeX support via remark/rehype
- **Deployment:** GitHub Actions and GitHub Pages (static export)

## Project Structure

```
src/
├── app/              # Next.js pages
├── components/       # Reusable React components
├── content/posts/    # MDX blog posts
├── content/reports/  # Markdown project reports
├── content/lectures/ # Markdown lecture pages, one folder per course
├── data/             # Typed, shared content
└── lib/              # Content repositories, rendering, metadata and shared utilities
public/
├── assets/img/       # Images and media
├── assets/teaching/  # Course assignment files
└── CNAME            # Custom domain
docs/source-slides/   # Original tutorial slides (PDF), kept out of the site
tools/lectures/       # Python tools that turn the slides into lecture pages
```

## Getting Started

### Development

```bash
npm install
npm run dev          # Start dev server at http://localhost:3000
```

### Build & Deploy

```bash
npm run build         # Generate static export to `out/`
npm exec --yes --package=serve@14 -- serve out --listen tcp://127.0.0.1:3000
```

A push to `master` builds and uploads the site. A separate job publishes that build
to GitHub Pages. If only publishing fails, select **Re-run failed jobs** in the
workflow run to retry without rebuilding.

## Features

- Responsive home page built with Tailwind CSS. On wide screens, About spans both columns beneath the portrait and Skills, with Career and Education side by side below it. On phones, About follows the portrait.
- Dark/light theme toggle
- Blog with syntax highlighting and LaTeX rendering
- Responsive skills radar chart rendered with SVG
- Timeline components for experience/education
- Table of contents for blog posts

## Project reports

All eight entries on [Projects](./src/data/projects.ts) open local articles at
`/projects/<reportSlug>`. Each uses the same Markdown, KaTeX, typography and linked table
of contents as a blog post, without appearing in the blog feed. The original three
PDFs are archived in [docs/source-reports/](./docs/source-reports/), outside the
published site. The other five reports include their notebooks' code and saved outputs.

To add a report, set `reportSlug` and add a [Markdown file](./src/content/reports/)
of the same name with `title` and `description` front matter. Use numbered references
with linked titles, as in the blog. Store WebP figures under
[public/assets/img/reports/](./public/assets/img/reports/); use the `responsive-img`
class, explicit dimensions, and a smaller `srcset` candidate for large figures.
Keep the native-resolution WebP as the figure's anchor. The report viewer
enhances it with a keyboard accessible dialog; the link also works without
JavaScript. Give each figure a `figcaption`, using short labels within galleries.

For blog posts and project reports, label code fences `python`, `pseudocode`, or
`bibtex` for build-time syntax highlighting in both themes. Use `text` for saved
output or prose examples; unlabelled blocks and inline code also remain plain.
For an annotated listing, use fence metadata such as `python focus=3` to mark a
source line without adding characters to copied code. Put a standalone bold
caption immediately above each report table. Wrap prose comparison tables in
`<div class="report-table stack-table">` so their captions span the full width
and their rows show column labels on narrow screens. Keep numeric comparisons
in columns. Bold a body cell only when it is the row header; use GFM alignment
markers for numeric columns. Setup cells and
mechanical logs may use native `details`, with the complete original fence inside.
Follow the [editorial style rule](./AGENTS.md) when writing
or revising prose, including captions and output labels.

See the [conversion and evaluation report](./docs/project-report-evaluation.md) for the
source inventory, fidelity checks and visual inspection results.
The [implementation summary](./docs/report-readability-changes.md) lists the
42 approved editorial changes and the measured before and after results.

## Interactive reading

The [round two release checklist](./docs/interactive-reading-release.md) covers the
twenty additions to the reports and the Attention article. Saved plots and code
remain in the static page. Optional inspectors load when opened, and worked
examples are explicitly distinguished from recorded results. A link to an
inspector's fragment opens it directly. The original article, figures and
print content remain available without the inspectors.

To run the reading regression tests, build and serve the export as above, then
run `npx playwright-core install chromium` and `npm run test:reading`. If Chromium
is already installed, set `CHROMIUM_PATH` to its executable instead. A different
local preview origin can be selected with `READING_BASE_URL`.

## Teaching lectures

Each tutorial deck in [`docs/source-slides/`](./docs/source-slides/) has an interactive
lecture page at `/teaching/<course>/lecture-<n>`, written in
[`src/content/lectures/`](./src/content/lectures/). Like the report PDFs, the decks are
source material kept outside the published site, and no page links to them. Lecture
titles and summaries live in [`src/data/courses.ts`](./src/data/courses.ts), and each
course page lists its lectures.

A lecture page keeps the wording, mathematics and figures of its slides, without the
theme and the presenter's name. Typos and clear mistakes in the slides are corrected, and
each page lists the words it changed in its front matter, so the fidelity check can still
compare it with its deck. Problems appear as cards, and each solution stays
collapsed until the reader opens it. Where the slides revealed an answer one line at a
time, the page does too, with Back, Next step and Show all controls. REPL sessions replay
one line at a time, and inline answers wait behind a button. "Show all solutions" opens
everything at once, for revision. Captioned figures open in the zoomable viewer.
Previous and next links connect the lectures, and the breadcrumb returns to the course.
Without JavaScript, and in print, every step and answer is visible.

The pages are generated from the PDFs by the Python tools in
[`tools/lectures/`](./tools/lectures/README.md), which also document the lecture Markdown
directives and the curation workflow:

```bash
uv run --project tools/lectures lectures draft comp335/lecture-2      # PDF to Markdown and figures
uv run --project tools/lectures lectures preview comp335/2 --overlays # slide images for review
uv run --project tools/lectures lectures check                        # word by word fidelity check
npm run test:lectures                                                 # math, directives and figures
```

## Mobile Optimizations

- Narrow project cards center the thumbnail above the title. When there is room,
  the thumbnail and title share a header above a full-width description. On wide
  cards, the opening lines sit beside the thumbnail and continue at full width
  below it. The GitHub and Report links wrap as needed.
- **Publication cards:** The figure sits beside the publication details on wide cards and above them on narrow cards. Abstract and Cite each open across the full card width below both. BibTeX wraps, with Copy on its own row.
- **Header overflow handling:** Job title abbreviates to "Sr." on mobile and scrolls smoothly with marquee animation when text exceeds container width
- **Radar chart responsiveness:** Skill labels scale down from 12px to 10px on narrow screens (<400px width) to prevent overlap
- **Dynamic resize detection:** Components respond to orientation changes and window resizing in real-time

## License

See [LICENSE.txt](LICENSE.txt) for details.
