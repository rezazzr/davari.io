---
corrections:
  - 'Use pumping lemma → Use the pumping lemma'
  - 'is not a CFG → is not a CFL'
  - 'is perfect square → is a perfect square'
  - 'Pumping Lemma for CFG → Pumping Lemma for CFL'
  - 'Definition If $L$ is a context-free language → Lemma If $L$ is a context-free language'
---
## Definition

### Pumping Lemma for CFL

:::block[Lemma]
If $L$ is a context-free language, then there is a pumping number $p$ (the pumping length) where, if $s$ is any string in $L$ of length at least $p$, then $s$ may be divided into 5 pieces $s = uvxyz$ satisfying the conditions:

1. for each $i \ge 0$, $uv^i xy^i z \in L$
2. $|vy| > 0$
3. $|vxy| \le p$
:::

## Question 1

:::problem[Question 1]
Use the pumping lemma to show that $L$ is not a CFL:

$$
L = \Big\{a^i b^j c^k|0 \le i \le j \le k\Big\}
$$
:::

## Question 2

:::problem[Question 2]
Use the pumping lemma to show that $L$ is not a CFL:

$$
L = \{ww|w \in \{0, 1\}^*\}
$$
:::

## Question 3

:::problem[Question 3]
Use the pumping lemma to show that $L$ is not a CFL:

$$
L = \big\{0^i 10^i 10^i|i > 1\big\}
$$
:::

## Question 4

:::problem[Question 4]
Use the pumping lemma to show that $L$ is not a CFL:

$$
L = \big\{a^i b^j c^i d^j|i, j \ge 1\big\}
$$
:::

## Question 5

:::problem[Question 5]
Use the pumping lemma to show that $L$ is not a CFL:

$$
L = \{w \in \{0, 1\}^* : |w| \text{ is a perfect square}\}
$$
:::
