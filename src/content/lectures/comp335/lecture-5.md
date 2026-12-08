---
corrections:
  - 'Convert the following RG to NFA → Convert the following RG to an NFA'
---
## RegEx to CFG

:::problem[Example 1]
Build a CFG $G$ for the RegEx $(0 + 1)^*111$.
:::

## NFA to CFG

:::problem[Example 2]
Convert the following NFA to a CFG.

::figure[NFA to a CFG]{src="/assets/img/lectures/comp335/lecture-5/figure-01.webp" width=393 height=211 alt="NFA with states q0, q1, q2 and q3. An arrow points into the start state q0, which loops on 0,1. q0 goes to q1 on 0 and to q2 on 1. q1 goes to q3 on 0 and q2 goes to q3 on 1. q3 is the only accepting state, drawn as a double circle."}
:::

:::problem[Example 3]
Convert the following NFA to a CFG.

::figure[NFA to a CFG]{src="/assets/img/lectures/comp335/lecture-5/figure-02.webp" width=606 height=119 alt="NFA with states q0, q1, q2 and q3 in a row. An arrow points into the start state q0, which loops on 0,1. q0 goes to q1 on 1, q1 goes to q2 on 0,epsilon and q2 goes to q3 on 1. q3 is the only accepting state, drawn as a double circle, and loops on 0,1."}
:::

## Regular Grammar to NFA

### RG to NFA

:::problem[Example 4]
Convert the following RG to an NFA:

$$
\begin{aligned}
S &\to aS && (1) \\
S &\to aA && (2) \\
A &\to cB && (3) \\
B &\to aB && (4) \\
B &\to bB && (5) \\
B &\to \lambda && (6)
\end{aligned}
$$
:::

:::problem[Example 5]
Convert the following RG to an NFA:

$$
\begin{aligned}
S &\to abS|bX|\lambda && (1) \\
X &\to aS|bX|b && (2)
\end{aligned}
$$
:::
