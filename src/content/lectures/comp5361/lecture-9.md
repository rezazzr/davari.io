---
corrections:
  - 'returns set of zero → returns a set of zero'
  - 'An example of NFA → An example of an NFA'
  - 'defined in slide 5 → defined in the example above'
  - 'seen in slide 5 → seen in the first example'
  - 'NFA is exactly like DFA → An NFA is exactly like a DFA'
---
## Nondeterministic Finite Automata (NFA)

:::block[Definition]
An NFA is exactly like a DFA but with a different definition for the transition function $\delta$.

- **DFA Transition Function**: A function that takes a state and input symbol as arguments and returns **exactly one state**.
- **NFA Transition Function**: A function that takes a state and input symbol as arguments and returns a **set of zero, one, or more states**.
:::

:::problem[Example]{#nfa-example}
::figure[An example of an NFA.]{src="/assets/img/lectures/comp5361/lecture-9/figure-01-corrected.webp" width=471 height=235 alt="NFA with states q0 to q5, start state q0 and accepting states q1 and q2. On 0, q0 goes to both q1 and q2. q1 goes to q3 on 1, q3 goes to q4 on 0, and q4 goes back to q1 on 1. q2 goes to q5 on 1, and q5 goes back to q2 on 0."}
:::

:::block[Formal Definition]
An NFA is a 5-tuple:

$$
N = (Q, \Sigma, \delta, q_0, F)
$$

Where,

- $Q$ is a finite set of states.
- $\Sigma$ is a finite set of input symbols.
- $q_0 \in Q$ is the start state.
- $F \subseteq Q$ is the set of final or accepting states.
- $\delta$, the transition function, is a function that takes a state in $Q$ and an input symbol in $\Sigma$ as arguments and returns a **subset** of $Q$.
:::

:::block[Definition]
- **The Extended Transition Function**: The extended transition function of $\delta$ is denoted by $\hat{\delta}$. It takes a state $q$ and a string of input symbols $w$ and returns the **set of states** that the NFA is in if it starts in state $q$ and processes the string $w$.
:::

:::problem[Example]
Find the following values for the NFA defined in [the example above](#nfa-example).

1. $\hat{\delta}(q_0, 0)$
2. $\hat{\delta}(q_2, 0)$
3. $\hat{\delta}(q_0, 010)$
:::

:::block[Definition]
- **The Language of an NFA**: The language of an NFA is the set of strings $w$ in $\Sigma^*$ such that $\hat{\delta}(q_0, w)$ contains at least one accepting state.

$$
L(N) = \{w|\hat{\delta}(q_0, w) \cap F \neq \emptyset\}
$$
:::

## Examples

:::problem[Example 1]
Build a DFA for the NFA seen in [the first example](#nfa-example).
:::

:::problem[Example 2]
Build a DFA for the following NFA.

::figure[NFA to DFA example.]{src="/assets/img/lectures/comp5361/lecture-9/figure-02.webp" width=608 height=115 alt="NFA with start state q0 and accepting state q3. q0 has a self-loop on 0,1 and goes to q1 on 1. q1 goes to q2 on 0,1, and q2 goes to q3 on 0,1."}
:::

:::problem[Example 3]
Build a DFA for the following NFA.

::figure[NFA to DFA example.]{src="/assets/img/lectures/comp5361/lecture-9/figure-03.webp" width=393 height=211 alt="NFA with start state q0 and accepting state q3. q0 has a self-loop on 0,1, goes to q1 on 0 and goes to q2 on 1. q1 goes to q3 on 0, and q2 goes to q3 on 1."}
:::
