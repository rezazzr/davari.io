---
corrections:
  - 'What is the set of alphabet → What is the alphabet set'
---
## Languages

:::block[Operations]
Let $\Sigma = \{0, 1\}$

**Example 1**: $\Sigma^1$ :answer[$= \{0, 1\}$]

**Example 2**: $\Sigma^2$ :answer[$= \{00, 01, 10, 11\}$]

**Example 3**: $|01|$ :answer[$= 2$]

**Example 4**: $|\epsilon|$ :answer[$= 0$]
:::

:::block[Concatenation]
Let $x = 01101$ and $y = 110$, then:

1. $xy$ :answer[$= 01101110$]
2. $yx$ :answer[$= 11001101$]
:::

:::block[Language]
**Example 1**: The language of all words consisting of $n$ 0’s followed by $n$ 1’s, for some $n \ge 0$: :answer[$\{\epsilon, 01, 0011, 000111, \ldots\}$]

**Example 2**: The empty language: :answer[$\emptyset$]

**Example 3**: The language consisting of only the empty string: :answer[$\{\epsilon\}$]
:::

## DFA

:::problem[Example 1]
For the following DFA determine:

- The alphabet set.
- Its transition table.
- Its language.

::figure[Example 1 DFA]{src="/assets/img/lectures/comp335/lecture-2/figure-01.webp" width=528 height=115 alt="DFA with states q1, q2 and q3. An arrow points into the start state q1. q2 is the only accepting state, drawn as a double circle. q1 loops on 0 and goes to q2 on 1. q2 loops on 1 and goes to q3 on 0. q3 goes back to q2 on 0, 1."}
:::

:::problem[Example 2]
Build a DFA that identifies the non-negative multiples of 3.

- What is the alphabet set?
- What is the transition diagram?
- What is the transition table?
:::

:::problem[Example 3]
Build a DFA that identifies the non-negative multiples of 5.

- What is the alphabet set?
- What is the transition diagram?
- What is the transition table?
:::

:::problem[Example 4]
Build a DFA that identifies the non-negative powers of 2.

- What is the alphabet set?
- What is the transition diagram?
- What is the transition table?
:::
