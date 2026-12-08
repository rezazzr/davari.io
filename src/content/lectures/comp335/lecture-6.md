---
corrections:
  - 'maybe divided → may be divided'
  - 'lemmma → lemma'
  - 'otehr → other'
  - 'demonstrated that → demonstrate that'
  - 'part (1) and (2) → parts (1) and (2)'
  - 'Definition If $L$ is a regular language → Lemma If $L$ is a regular language'
---
## Theorem

### Pumping Lemma

:::block[Lemma]
If $L$ is a regular language, then there is a number $p$ (the pumping length) where, if $s$ is any string in $L$ of length at least $p$, then $s$ may be divided into 3 pieces, $s = xyz$, satisfying the following conditions:

1. for each $i \ge 0$, $xy^i z \in L$
2. $|y| > 0$
3. $|xy| \le p$
:::

## Application

:::problem[Question 1]
Prove $L = \{ww|w \in \Sigma^*\}$ is not regular.
:::

:::problem[Question 2]
Is the language $L = \{w_1w_2|w_1, w_2 \in \{a, b\}^*, |w_1| = |w_2|\}$ regular?
:::

:::problem[Question 3]
Prove $L = \left\{0^i 1^j|i > j \ge 0\right\}$ is not regular.
:::

:::problem[Question 4]
Consider the language $L = \left\{a^i b^j c^k|i, j, k \ge 0 \text{ and if } i = 1 \text{ then } j = k\right\}$.

1. Show that $L$ is not regular.
2. Show that $L$ acts like a regular language in the pumping lemma. In other words, give a pumping length $p$, and demonstrate that $L$ satisfies the 3 conditions of the pumping lemma for this value of $p$.
3. Explain why parts (1) and (2) do not contradict the pumping lemma.
:::

:::problem[Question 5]
Prove $L = \left\{1^{n^2}|n \ge 0\right\}$ is not regular.
:::
