# Interactive reading release

All twenty approvals are in the [eight project reports](http://127.0.0.1:3000/projects) and the [Attention article](http://127.0.0.1:3000/blog/attention-is-all-you-read). The figures and outputs remain records of the original experiments. None was rerun.

| ID | Before | Now |
| --- | --- | --- |
| [E01](http://127.0.0.1:3000/projects/policy-gradient-methods#compare-discount) | Three distant method galleries | Choose one of nine discount factors to compare all three saved plots, with their original axes and caveat. |
| [E02](http://127.0.0.1:3000/projects/variational-auto-encoders#interpolation-frames) | Tiny faces in a long strip | Step through eleven matching latent and pixel frames cropped from that same image. |
| [E03](http://127.0.0.1:3000/blog/attention-is-all-you-read#attention-clues) | The clues appeared with the question | Inspect the covered photograph, then reveal or hide the author's annotated panel. |
| [E04](http://127.0.0.1:3000/projects/adam-convergence#expected-slope) | The rare branch was described in prose | Reveal how −9.9 and +10.1 give an expected slope of +0.2. |
| [E05](http://127.0.0.1:3000/projects/reinforcement-learning-cricket#last-hit) | One shot table served two objectives | Choose a shot and compare expected immediate runs with the chance of chasing one point. |
| [E06](http://127.0.0.1:3000/projects/successor-representation#state-comparison) | Coordinates labeled a future-occupancy surface | Select a tile's label to compare the actual transition row with the saved, independently scaled surface. |
| [E07](http://127.0.0.1:3000/projects/neural-turing-machines#try-memory-shifts) | Two shift ranges in code | Roll one entry through five positions using only the offsets permitted by the selected range. |
| [E08](http://127.0.0.1:3000/projects/kernel-based-reinforcement-learning#compare-bandwidth) | A Gaussian kernel formula | Change bandwidth and compare the normalized weights of two illustrative neighbors. |
| [E09](http://127.0.0.1:3000/projects/road-crossing-aid#recorded-episode) | Eight storyboard frames | Also read them one at a time with the original transcript and cumulative reward. No action is added at termination. |
| [E10](http://127.0.0.1:3000/projects/variational-auto-encoders#texture-comparison) | Three entire faces | Compare forehead, nose or whole-face regions at equal magnification. |
| [E11](http://127.0.0.1:3000/projects/adam-convergence#experiment-panels) | A static four-panel key | Each key selects the original quadrant, including axes and legend. The VAE extension remains identified. |
| [E12](http://127.0.0.1:3000/projects/policy-gradient-methods#compare-updates) | Three complete functions to scan | Align the original highlighted initialization, critic or actor lines. Full functions remain linked. |
| [E13](http://127.0.0.1:3000/blog/attention-is-all-you-read#compare-context) | Two separated translation diagrams | Switch between fixed context and attention at the same reading position. |
| [E14](http://127.0.0.1:3000/blog/attention-is-all-you-read#multi-head-attention) | 486 px of page width on a 390 px phone | Labeled tables and reflowable equations fit at both 320 and 390 px without clipping. |
| [E15](http://127.0.0.1:3000/blog/attention-is-all-you-read#figure-2) | Dark arrows could disappear; figures were not links | All nine blog figures have captions and native links. Only the three transparent line drawings receive a light backing. |
| [E16](http://127.0.0.1:3000/projects/variational-auto-encoders#4-quantitative-evaluations) | Estimates and caveats looked like ordinary paragraphs | The VAE estimate emphasizes its value and conditions; the Acrobot source note has a quieter margin. |
| [E17](http://127.0.0.1:3000/projects/neural-turing-machines#figure-4) | Enlarged view showed alt text rather than the caption | The dialog carries the actual caption, original file link and a copyable article permalink. |
| [E18](http://127.0.0.1:3000/projects/adam-convergence#224-vae) | Related experiments were not linked | ADAM links to the VAE architecture and Cricket to the kernel study, with a reason for each link. |
| [E19](http://127.0.0.1:3000/projects/neural-turing-machines) | NTM attention example was buried in the report | A small linked figure accompanies the lead; phones show just the invitation. |
| [E20](http://127.0.0.1:3000/projects/successor-representation#44-analysis-of-the-result) | Long results sections ended without a route back | SR and Acrobot now link back to the specific methods at the end of their results. |

**Verification:** Production build and type-check, targeted ESLint, five browser regression tests and 36 article/viewport checks. All 105 original figure placements, report code cells, text outputs and original deep links are retained. The source figures and no-JavaScript reading path remain intact; keyboard interaction, clipboard permalinks, focus restoration and printing were checked.
