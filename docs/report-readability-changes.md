# Report improvements: before and after

**42 of 42 approved items implemented across all eight [local reports](http://127.0.0.1:3000/projects).** No experiment was rerun. The four source checks are identified below.

## One minute review

| What to inspect | Before | Now |
| --- | --- | --- |
| [Policy Gradient gallery](http://127.0.0.1:3000/projects/policy-gradient-methods#figure-1) | First ten charts: 3,878 px tall on desktop | 1,144 px, **71% shorter**. Nine labeled panels, then the combined chart at reading size. |
| [Road Crossing storyboard](http://127.0.0.1:3000/projects/road-crossing-aid#323-trained-agent-behavior) | Eight frames and logs: 4,456 px tall on desktop | 1,176 px, **74% shorter**. Each recorded step keeps its transcript. |
| [Phone navigation](http://127.0.0.1:3000/projects/kernel-based-reinforcement-learning) | Five reports started below the first screen | All eight begin on the first screen. Function Approximation's body starts at 495 px instead of 1,123 px. |
| [Figure comparison](http://127.0.0.1:3000/projects/neural-turing-machines#figure-3) | Readers scrolled between the reference and the experiment | Labeled maps sit together on desktop and stack on phones. Selecting a figure opens it in place. |
| Links and captions | Light theme link contrast 2.34:1; 16 visible figure captions | **6.91:1** in light mode, **10.49:1** in dark mode; all **96** figures have captions or panel labels. |

Measurements are from the live export at 1440 × 900 and 390 × 844. On the phone, the first Policy Gradient group is 59% shorter and the storyboard is 57% shorter.

## Complete checklist

| ID | Before | After |
| --- | --- | --- |
| S1 | Topic descriptions were metadata only. | Seven reports show their description before Contents; Cricket shows its existing abstract once. |
| S2 | Every contents list was expanded. | A keyboard accessible disclosure shows the section count; collapsed on phones, open on desktop. |
| S3 | Text links were pale in light mode. | Higher contrast greens, underlined prose links and a visible keyboard focus outline. |
| S4 | Notebook figures relied on alt text and nearby prose. | All 80 notebook placements have visible cues; galleries use short panel labels. |
| S5 | Progress, object representations and repeated warnings interrupted results. | Thirteen mechanical transcripts are expandable. Mixed warning/result blocks and agent decisions remain visible. |
| S6 | Setup code had the same prominence as the experiment. | Fifteen disclosures contain 19 setup or display cells. Algorithms remain expanded. |
| S7 | The seven original data tables lacked semantic captions. | All 15 current tables have captions and column headers, with row headers where applicable and comparable numbers aligned. |
| S8 | Inconsistent heading case, copy slips and dense paragraphs. | Sentence case, corrected prose and shorter passages. Existing destinations, quotations and code remain intact. |
| S9 | Enlarging an image navigated away. | A native dialog identifies the figure; Escape or Close returns focus to the same thumbnail. Original links work without JavaScript. |
| V1 | Training conditions were scattered. | Table 1 groups the train/validation counts, epochs, batch size and Adam settings beside the Colab limitation. |
| V2 | Readers had to infer which face showed which texture. | Figure 2 has a three-line panel key and a full-size inspection link. |
| V3 | Multipart captions were dense sentences. | Latent changes and interpolation rows have separate labels; formulas and annotations are retained. |
| V4 | The quantitative result was buried in the derivation. | 2.51 bits per pixel is labeled as this model's estimate using 2,000 importance samples. |
| A1 | The variance update was hard to spot. | AMSGRAD line 7 is marked and links to ADAM's current estimate. |
| A2 | Four panels were described across several sections. | A four-row key separates three reproductions from the VAE extension and qualifies the VAE result. |
| A3 | The rare branch and target were separated from the visual evidence. | Equation 1 now connects probability 0.01 and target −1 to Figure 2(a). |
| A4 | The printed loop guard looked runnable. | **Source check:** initialization at 1 and the guard `t ≤ 0` are explained; neither was silently corrected. |
| C1 | One long paragraph introduced the rules. | Three questions explain the target, turn endings and risk, retaining both examples. |
| C2 | Comparing the environments required zooming into an image. | The original diagram is followed by text tables for shots, probabilities, observations, rewards and objectives. |
| C3 | Two teams and two value estimators were easily confused. | A linked method map distinguishes the agents from the estimators. |
| C4 | Different performance measures appeared in succession. | Cues name each metric and test condition, including the unreachable targets of 40 and 50. |
| G1 | Two value surfaces and a scalar were hard to compare. | SR and TD(0) are paired; the scalar is identified as the sum of squared differences. |
| G2 | Reward phases and absolute errors could be mistaken for one scale. | Phase pairs explain the switch at 20,000 episodes and separate normalization; unscaled plots stay separate. |
| G3 | Starting coordinates were inside small plot images. | Each tile has a visible `(row, column)` label; the approved 4×4 layout is unchanged. |
| G4 | The eigenvectors and map were distant. | Reciprocal links and a color key connect them without shrinking the 64-panel figure. |
| P1 | Three long runs of ten charts. | Each method has a labeled nine-panel sweep plus a separate combined chart. |
| P2 | Readers had to compare three functions line by line. | A trace matrix links directly to the three unchanged implementations. |
| P3 | The conclusion read like a ranking. | A table ties the reported 25, 25 and 26 to settings and the limited stochastic training budget. |
| P4 | The labels implied an effective lambda and normalized averages. | **Source check:** the one-step update ignores lambda; the plotting cells do not assign their division results. No series was recomputed. |
| N1 | Attention maps were separated by prose and display calls. | The published reference and the length-ten, 200-epoch experiment are explicitly paired. |
| N2 | Two numbered sets of equations were separated. | Corresponding dependencies align by operation; all six expressions and the circularity explanation remain. |
| N3 | Controller constraints were spread across a list. | A five-row lookup table distinguishes requirements from chosen transformations. |
| N4 | The changed Python line was easy to miss. | Both complete listings label and highlight their shift range; copied text has no added markers. |
| N5 | The purpose of successive loss views was implicit. | Full-size captions identify individual histories, common axes and the two-controller detail. |
| K1 | Helper names appeared like mathematical variables. | Four linked steps connect weighting, tensor construction, iteration and action selection to the code. |
| K2 | Opposite scoring directions were easy to overlook. | A comparison table explains steps balanced versus steps to goal, sample counts and test budgets. |
| K3 | The Acrobot axis used CartPole wording. | **Source check:** the note explains the 2,000-step cap, completed trials and zero sentinel. The original image remains. |
| K4 | Plotted settings and later observations blended together. | CartPole's reported pair and Acrobot's fixed bandwidth are identified; the 10,000-sample observation is separate. |
| R1 | Eight observations and their logs formed a long column. | An ordered storyboard pairs each image with its actual transcript, including the repeated frame and final status. |
| R2 | The hackathon concept and its evaluation could be conflated. | The opening describes the 15-state, three-action simulation without implying a traffic safety evaluation. |
| R3 | Negative “accuracy” and the final reward lacked context. | The score is explained relative to reward 4; the random mean is distinguished from the final learned entry. |
| R4 | A frame title implied a verified postaction view. | **Source check:** the code displays the prior observation. Neutral step labels and the three implemented actions are explicit. |

**Verification:** Production build, type-check and targeted lint passed. Compared all eight pages with their previous exports at 320, 390, 768 and 1440 CSS pixels. All 96 original image placements, 77 Python cells, 28 saved text outputs, displayed source equations, citation destinations and original fragment IDs were retained. No page overflow or KaTeX errors were found. Keyboard operation, focus return, the plain image fallback and printing of closed transcripts were tested. The three archived PDFs still match their original checksums.
