---
corrections:
  - 'the language consists of words → the language that consists of words'
  - 'English alphabet → the English alphabet'
  - 'GNFA has the following → A GNFA has the following'
  - 'with $\lambda$ connection → with a $\lambda$ connection'
  - 'by $\lambda$ connection → by a $\lambda$ connection'
  - 'L = (01)^* → L = (\lambda + 1)(01)^*(\lambda + 0)'
  - 'words of length 5 → words of length at most 5'
---
## Regular Expressions

:::problem[Example]
Express the following languages using regular expressions.

1. $L$ is the language that consists of alternating 0’s and 1’s.
2. $L$ is the language that consists of either 1’s or 0’s in multiples of 3.
3. $L$ is the language that consists of words of length at most 5 using the English alphabet that start with $ax$.
:::

:::solution
1. $L = (\lambda + 1)(01)^*(\lambda + 0)$
2. $L = (000)^* + (111)^*$
3. $L = ax(\{\lambda\} + \Sigma + \Sigma^2 + \Sigma^3)$ where $\Sigma$ is the English alphabet.
:::

## Finite Automata and Regular Expressions

:::block[Finite Automata to Regular Expression]
Our conversion starts with first converting the FA to a Generalized NFA (GNFA). A GNFA has the following characteristics/conditions:

1. The start state has transition arrows going to every other state but **no arrows** coming in from any other states.
2. There is only a **single accept** state, and it has arrows coming in from every other state but no arrows going to any other state. Furthermore, the accept state is not the same as the start state.
3. Except for the start and accept states, one arrow goes from every state to every other state and also from each state to itself.
:::

:::block[GNFA Construction]
- If condition 1 is not already satisfied then create a new start state and connect it to the old start state with a $\lambda$ connection.
- If condition 2 is not satisfied then create a new accept state and connect the old accept state(s) by a $\lambda$ connection to it. Turn the old accept states to non-accept states.
- If condition 3 is not satisfied for some state $q$ create *dummy* connections with $\emptyset$ transitions.
:::

:::problem[Example]
Turn the following NFA to a GNFA.

::figure[NFA diagram.]{src="/assets/img/lectures/comp335/lecture-4/figure-01.webp" width=606 height=119 alt="NFA with states q0, q1, q2 and q3 in a row. An arrow points into the start state q0, which loops on 0,1. q0 goes to q1 on 1, q1 goes to q2 on 0,epsilon and q2 goes to q3 on 1. q3 is the only accepting state, drawn as a double circle, and loops on 0,1."}
:::

:::problem[Example]
Find the regular expression of the following GNFA over $\Sigma = \{a, b\}$:

::figure[GNFA to RegEx.]{src="/assets/img/lectures/comp335/lecture-4/figure-02.webp" width=314 height=310 alt="GNFA with states Start, q1, q2 and accept, where accept is drawn as a double circle. Start goes to q1 on a, to q2 on empty and to accept on b. q1 loops on b, goes to q2 on aa and goes to accept on ba. q2 loops on a, goes to q1 on b and goes to accept on a."}
:::

:::problem[Example]
Build an NFA for the following regular expression:

$$
R = (00 + 11)^*1
$$
:::
