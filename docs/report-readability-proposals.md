# Project report design review

**Approved and implemented.** This document preserves the original review and its decision IDs. See the [before and after report](./report-readability-changes.md) for what shipped and the measured results. The review used the [local Projects page](http://127.0.0.1:3000/projects) at 1440 × 900 in light mode and 390 × 844 in dark mode.

The strongest design principle from that grid is not “make pictures smaller.” It is **put the evidence for one comparison in the same view**. A set of nine parameter sweeps benefits from thumbnails. A graph with nine curves and a legend needs room. A sequence of actions needs its original order.

## Recommended first pass

1. **P1: Policy Gradient galleries.** The largest measured saving. [View the proposed layout](./policy-gradient-layout-preview.webp).
2. **R1: Road Crossing storyboard.** Keep each observation beside its actual output instead of making the reader remember the previous frame.
3. **G1 and N1: Two direct visual comparisons.** Put the two value surfaces together in Successor Representation, and the published and experimental attention maps together in Neural Turing Machines.
4. **S2 and S3: Mobile navigation and link contrast.** These help readers across the collection without rewriting the research.

Each item has an ID in the implementation report. Items marked **Author check** were resolved with notes about the actual source, not by guessing at a correction.

## Shared proposals

**S1. Put the research question before the contents.** Each article already has a short description used in its page metadata. Use it as a lead below the title, as the blog uses an excerpt. For Cricket, use the existing abstract rather than adding a second summary. Keep **All projects** and the current wide article layout.

**S2. Make long contents lists optional on phones.** At 390 × 844, five of the eight article bodies begin below the first screen. The Function Approximation contents alone occupies 774 CSS pixels. Use a keyboard accessible “Contents (20 sections)” disclosure on phones, open the list on desktop, and keep every existing heading link. Do not hide the report itself.

**S3. Darken links in the light theme.** Ordinary green article links measured 2.34:1 against the light page background and 7.23:1 against the dark background. Keep the green identity, but use a darker shade for light mode text, retain underlines in prose, and verify at least 4.5:1 contrast and a visible keyboard focus indicator. The syntax highlighting does not need a new palette.

**S4. Give notebook figures visible reading cues.** The 16 PDF figure placements have captions. The 80 notebook image placements have alt text but no figure captions. Add a short caption where the nearby prose or chart title does not already answer *what is being compared*. For a gallery, use one shared caption and short panel labels, not 16 repetitions of the same sentence.

**S5. Put mechanical output behind a meaningful label.** Examples are the ten progress messages for each Policy Gradient training run, the Matplotlib object representation before the SR surfaces, and repeated Gym warnings before the Acrobot chart. Keep every line in an expandable transcript. Leave numerical results, substantive warnings and agent decisions visible. A warning followed by a result is not a disposable log.

**S6. Distinguish setup code from the experiment.** Offer a native disclosure for installation, imports, file uploads or image display calls when they interrupt the explanation. Keep algorithm definitions and experimental differences expanded. For example, “Show the image display call” can replace the visual prominence of `Image('paper_rw.jpg')` without hiding the attention map or changing the code.

**S7. Make tables easier to navigate and compare.** None of the seven HTML data tables currently has a semantic table caption. Associate each with its existing title or a short descriptive caption, identify row and column headers, and align comparable numeric values. Keep signs, precision, units and the already transposed NTM table. Do not introduce sideways scrolling.

**S8. Do a prose only copy pass.** Break long paragraphs at changes of idea, standardize heading case, and correct clear slips such as “the the three models” in VAE and “therE” in SR. Preserve the existing heading destinations if a heading changes. Do not “clean up” identifiers, plot labels, quotations, mathematical notation or reported values under this approval.

**S9. Optional: enlarge a figure without losing the reading position.** The existing image links work and should remain the fallback. If closer inspection is frequent, offer an accessible enlarged view that identifies the figure, closes with Escape, and returns focus to the same thumbnail. Pilot it on one gallery before introducing it across the site. No carousel should be required to see the figures.

## Variational Auto Encoders

[Inspect the report](http://127.0.0.1:3000/projects/variational-auto-encoders)

**V1. Gather the training conditions next to the architecture.** The sample sizes and optimizer settings are in prose, while Table 1 contains batch size and epochs. Make a compact setup summary with 10,000 training examples, 1,000 validation examples, batch size 128, 200 epochs, learning rate 0.0002 and the stated momentum setting. Keep the Colab limitation visible so these are not mistaken for full dataset results.

**V2. Give Figure 2 a three line reading key.** Label (a) transposed convolution, with the observed checkerboard texture; (b) nearest neighbor, with sharper pixelated edges; and (c) bilinear, with smoother detail. The three faces are already one image. Preserve the triptych and link the existing forehead and nose inspection cue to the native image, rather than making three smaller copies.

**V3. Break up the multipart captions.** Use separate labeled lines for the three latent changes in Figure 5 and the two interpolation rows in [Figure 6](http://127.0.0.1:3000/projects/variational-auto-encoders#figure-6). In Figure 6 the first row interpolates in latent space; the second blends pixels. Keep both formulas and the red circles. This lets a reader identify a row without first parsing the entire caption.

**V4. Label the quantitative result beside its derivation.** Add a restrained “Reported estimate: 2.51 bits per pixel” next to [section 4](http://127.0.0.1:3000/projects/variational-auto-encoders#4-quantitative-evaluations), with the stated 2,000 importance samples. Do not present it as a general benchmark or silently change the original equation’s `bbp` notation.

## Reproducing ADAM and Beyond

[Inspect the report](http://127.0.0.1:3000/projects/adam-convergence)

**A1. Point to the algorithmic difference.** Mark line 7 of [AMSGRAD](http://127.0.0.1:3000/projects/adam-convergence#algorithm-2) with a short label: “Keep the larger variance estimate.” Link back to how ADAM uses its current estimate. This is easier to compare on a phone than placing two complete algorithms side by side. Keep the numbered lines, highlighting and KaTeX intact.

**A2. Map the four experiments to Figure 2.** Give the reader a four row key: synthetic case (a), MNIST logistic regression (b), MNIST neural network (c), and the additional VAE study (d). Explicitly distinguish the three reproductions from the authors’ extension. For panel (d), retain the qualification that the losses may approach the same value.

**A3. Make the rare event example readable before the plot.** Put one sentence beside [equation 1](http://127.0.0.1:3000/projects/adam-convergence#equation-1) identifying the 0.01 probability branch and the target solution of −1. Then point to the observed behavior in panel (a). Keep the piecewise equation; a general claim that ADAM never converges would misrepresent this example.

**A4. Author check: distinguish the printed algorithm from runnable instructions.** Both transcribed procedures initialize `t = 1` and then say `while t ≤ 0`. Readers can reasonably stop there. A small source note could acknowledge what the PDF prints. Only an author confirmed correction should supply a different guard or update rule; never edit the archival transcription silently.

## Reinforcement Learning for Sports: Cricket

[Inspect the report](http://127.0.0.1:3000/projects/reinforcement-learning-cricket)

**C1. Divide the rules into three questions.** The overview begins with a 566 word paragraph. Break it into “How is the target set?”, “How does a turn end?” and “Why change the risk of a shot?” Keep the final hit and one point to win examples. They explain the decision better than a shortened generic description of cricket would.

**C2. Make the two environments readable without zooming.** [Figure 1](http://127.0.0.1:3000/projects/reinforcement-learning-cricket#figure-1) is an image of a table. Provide an accessible text table beside it or immediately below it. Show the shared actions and success probabilities once, then contrast the teams’ observations, rewards and objectives. Keep the original figure and the six hit, two member experimental setting.

**C3. Add a method map at the start of Methodology.** Link from “Team 1: set a target” to the three tabular methods and from “Team 2: chase a target” to actor critic and kernel learning. Identify `Q₁` and `Q₂` in the update equations as two estimators, not the two cricket teams. This short distinction helps readers follow the existing derivations.

**C4. Pair each result with the condition it tests.** Name the metric before each chart: Agent 1 average score, Agent 2 average return in Figure 4, then wins over 1,000 games in Figure 5. Give Figures 6, 7 and 8 separate cues for sample count, discount factor and target score. Keep the unreachable targets of 40 and 50 visible. Do not turn different experiments into a single leaderboard.

## General Value Functions and Successor Representation

[Inspect the report](http://127.0.0.1:3000/projects/successor-representation)

**G1. Pair the SR and TD(0) value surfaces.** [Figures 19 and 20](http://127.0.0.1:3000/projects/successor-representation#figure-19) are two views readers are explicitly asked to compare. Put them in equal sized panels labeled “SR” and “TD(0)”. Keep Figure 18 and its scalar comparison separate. Label `0.00013591532935048974` as the **sum of squared differences**, which is what the adjacent code computes.

**G2. Pair the reward change plots within their original outputs.** In [section 4.4](http://127.0.0.1:3000/projects/successor-representation#44-analysis-of-the-result), show Figures 21 and 22 together for SR, and 24 and 25 together for TD(0). Label the reward switch at 20,000 episodes in the surrounding text. Each percentage plot uses its own starting error as 100%. Keep Figures 23 and 26 separate because they show unscaled norm error.

**G3. Add coordinate labels outside the approved grid, if desired.** A compact row and column key from 0 to 3 would make a particular starting state identifiable on a phone without opening the picture. Keep the approved 4×4 arrangement, alt text, image order and native links. This is a label change, not a second gallery redesign.

**G4. Connect the eigenvectors with the environment map.** Add reciprocal links or a small locator beside [Figure 27](http://127.0.0.1:3000/projects/successor-representation#figure-27) and Figure 28. Explain the map’s white holes and orange goal using the existing description. Figure 27 already contains 64 eigenvector panels; keep it large rather than putting it inside another thumbnail grid.

## Policy Gradient Methods

[Inspect the report](http://127.0.0.1:3000/projects/policy-gradient-methods)

**P1. Give each method a parameter gallery and an overview.** In sections 2.1.2, 2.2.2 and 2.3.2, show the first nine plots in ascending γ order in a 3×3 desktop grid; use two columns on a phone. Keep the tenth chart at its normal reading size because it has nine series and a baseline. Repeat this pattern separately for each method, not as one wall of 30 plots.

[View the original browser mockup](./policy-gradient-layout-preview.webp) or [inspect the implemented gallery](http://127.0.0.1:3000/projects/policy-gradient-methods#figure-1). The prototype reduced the first ten charts from 3,878 to about 1,135 CSS pixels on desktop and from 2,778 to about 1,095 on a phone. The [implementation report](./report-readability-changes.md) gives the final measurements.

**P2. Give readers a key to the three implementations.** Use three rows for traces on both actor and critic, the critic only, and neither. Name which trace vectors are maintained and link to each full function. Readers can then inspect the difference without mentally comparing three similar action selection loops.

**P3. Reformat the closing comparison.** Put the reported values 25, 25 and 26 alongside the associated settings. Keep the 300 episode training budget, ten runs and stochasticity caveat immediately next to the table. Use “reported” rather than presenting a one point difference as a statistically established winner. Do not make a new plot from those three numbers.

**P4. Author check: verify what the sweep and average represent.** The version without traces accepts lambda arguments but does not use them in its update. The plotting cells also show division by the run count without assigning the result. Before adding language about an “optimal lambda” or a normalized average, confirm the intended interpretation. Keep the saved code and figures unchanged.

## Neural Turing Machines

[Inspect the report](http://127.0.0.1:3000/projects/neural-turing-machines)

**N1. Compare the paper’s attention map with the experiment’s map.** In [section 2(d)](http://127.0.0.1:3000/projects/neural-turing-machines#d-visualizing-the-read-and-write-headsattention), label Figure 3 “Published reference” and Figure 4 “This experiment: length 10, trained for 200 epochs.” Place them side by side when legible, and consecutively with labels on phones. Preserve the aspect ratios, original attribution and red circles. Do not imply identical training conditions.

**N2. Align the two sets of dependency equations.** Section 1.2 uses numbers (1), (2) and (3) twice. Pair rows by operation under “As described in the paper” and “Used in our diagram.” This makes the time indices visible without changing a symbol. Keep the explanation of the circular dependency and the original diagram.

**N3. Turn the parameter constraints into a lookup table.** Use five rows for `g`, `γ`, `s`, `β` and `k`, with columns for the required range and the implemented transformation. Keep the reasoning about unconstrained `k` and the copy task below the table. Avoid implying that a design choice was required by the paper.

**N4. Highlight the changed shift range.** Label the two existing code blocks “Original shifts” and “Forward shifts”. Emphasize the `range` line in each: the second argument changes from `-n_shifts//2` to `0`. Keep both complete code listings copyable, with no change markers inserted into the Python.

**N5. Label the three training loss views rather than shrinking them.** Figures 5, 6 and 7 progress from individual histories, to a common plot for all three models, to a closer comparison of the two NTM controllers. Use those descriptions as captions. A three column grid here would obscure the scale change that motivates the last figure.

## Function Approximation in Reinforcement Learning

[Inspect the report](http://127.0.0.1:3000/projects/kernel-based-reinforcement-learning)

**K1. Show how the helper functions fit together.** At the start of section 1, link four steps: weight neighboring states, assemble the transition tensor, iterate values, then select an action. Use the actual function names as code, not as italic mathematical variables. Preserve the order and spelling of the saved definitions.

**K2. Explain the two scoring directions.** Before the tests, contrast “CartPole: more steps balanced is better” with “Acrobot: fewer steps to reach the goal is better.” The displayed experiments use 1,000 versus 5,000 sampled transitions per action and call the test functions with 1,000 versus 10 episodes, respectively. A shared percentage score would hide these differences.

**K3. Author check: explain the Acrobot axis and stopping rule.** [Figure 2](http://127.0.0.1:3000/projects/kernel-based-reinforcement-learning#figure-2) retains the CartPole wording about the pendulum falling. The Acrobot test accumulates steps for episodes that finish, caps a trial at 2,000 steps, and returns zero if none finish. Confirm the caption before describing a lower value as a better result. Do not edit the source image.

**K4. State what was varied next to each plot.** For CartPole, identify the reported bandwidth of 0.02 and γ of 0.1 as the best pair *in that experiment*. For Acrobot, the displayed sweep fixes bandwidth at 0.05 and varies γ. Keep the discussion of 10,000 samples separate from the plotted 5,000 sample experiment.

## Road Crossing Aid

[Inspect the report](http://127.0.0.1:3000/projects/road-crossing-aid)

**R1. Make the recorded trajectory a storyboard.** [Section 3.2.3](http://127.0.0.1:3000/projects/road-crossing-aid#323-trained-agent-behavior) uses 4,456 desktop CSS pixels for eight observations and their text. Give each frame a step number and keep its immediately following transcript with it. Use four columns on desktop and two on phones if the transcripts fit. Preserve the repeated image at steps 3 and 4, and do not invent an action for the terminal frame.

**R2. Put the scope of the demonstration first.** Distinguish the hackathon concept shown in Figure 1 from the reported evaluation: a policy in an environment built from 15 saved image states and three actions. Readers should understand what the experiment tested before encountering its “100%” result. Do not imply that the experiment measured safe crossings in traffic.

**R3. Explain the score before presenting the numbers.** The quantity labeled “accuracy” is computed from reward relative to 4, not by counting correctly classified images. That is why the random baseline can be −467.74%. Distinguish the mean random reward of −18.7097 from the learned value of 4.0 printed from the final recorded entry. Keep the original metric names, signed values and raw outputs available.

**R4. Author check: verify which state a frame depicts.** The code obtains `observation_new` but displays `imState[observation_old]` under the title “The State Reached Due to The Action”. Section 3.2 also mentions four FrozenLake actions, while this environment defines three. Neutral labels such as “Recorded step 3” are safe for R1; claims about the precise postaction view or a fourth action need confirmation.

## Conditions for any approved change

1. Keep all 96 figure placements, full resolution WebP links, captions or credits, code cells, saved outputs, equations, reference destinations and existing deep links. A visual regrouping is not a rerun or a new numerical comparison.
2. Check the chosen layouts on a phone and a wide screen, in light and dark themes. Labels must remain readable without relying on color. Keep code, math and the page free of new horizontal scrollbars.
3. Test any disclosure or enlarged view with a keyboard. A reader must be able to reach the original content, return to the same place and print the underlying material.
4. Apply the [prose style rule](../AGENTS.md) to new text. The existing blog width, highlighted code, numbered references, **All projects** link and approved occupancy grid are not redesign targets.
