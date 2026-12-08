---
corrections:
  - '$\{q_0, q_1, q_3\}$ → $\{q_0, q_1, q_2, q_3\}$'
  - 'Automato → Automata'
  - 'symbole → symbol'
  - 'we will end up at $\{q_0, q_3\}$ → we will end up at $\{q_0, q_1, q_3\}$'
  - 'is defined by as a function → is defined as a function'
  - 'each states → each state'
  - 'state expansions lead to → state expansions leads to'
  - 'followings → following'
  - 'exactly the same as for the algorithm → exactly the same as the algorithm'
  - 'accepted by a FA → accepted by an FA'
  - 'L is the language consists of → L is the language that consists of'
  - 'one arrows go → one arrow goes'
  - 'Please not that → Please note that'
  - 'GNFA form the FA → GNFA from the FA'
  - 'The following Automata is our block → The following Automaton is our block'
  - 'For any regular expressions $R$ → For any regular expression $R$'
  - 'L = (01)^* → L = (\epsilon + 1)(01)^*(\epsilon + 0)'
  - 'words of length 5 using English alphabet → words of length at most 5 using the English alphabet'
  - 'where $\Sigma$ is English alphabet → where $\Sigma$ is the English alphabet'
  - 'mentioned in the previous slide → mentioned above'
  - 'where we also need to consider the $\epsilon$-closure of each state. → where we also need to consider the $\epsilon$-closure of each state: For a state $q$ and an input symbol $a$, we take $q$ together with the states in its $\epsilon$-closure, follow their transitions on $a$, and then add the $\epsilon$-closure of every state we reach. A state is an accept state of the table if it is an accept state of the $\epsilon$-NFA or its $\epsilon$-closure contains one. This way the DFA also accepts the strings, such as $\epsilon$, that the $\epsilon$-NFA accepts by following $\epsilon$ transitions at the end. Unlike the traces above, each entry therefore also lists the states that can be reached by $\epsilon$ transitions after reading the symbol.'
  - '$q_0$ $\{q_0, q_1\}$ $\{q_0, q_1\}$ $\{q_0, q_2\}$ → $q_0$ $\{q_0, q_1, q_2\}$ $\{q_0, q_1, q_2\}$ $\{q_0, q_2\}$'
  - '$\star q_2$ $\{q_2, q_1, q_0\}$ $\{q_2, q_1\}$ $\{q_0, q_2\}$ → $\star q_2$ $\{q_2, q_1, q_0\}$ $\{q_2, q_1, q_0\}$ $\{q_2, q_1, q_0\}$'
  - 'We use $\epsilon$ connections to connect the accept state(s) of $R$ to the start state of $R$ and vice versa → We first create a new start state, which is also an accept state, and connect it to the start state of $R$ with an $\epsilon$ connection. We then use $\epsilon$ connections to connect the accept state(s) of $R$ back to the start state of $R$'
  # The deck text of Example 1's first table lists each row's subscripts after its letters.
  - '$\delta$ 0 1 $\to$ q q $\{q, q\}$ 0 0 0 1 → $\delta$ 0 1 $\to$ q q $\{q, q, q\}$ 0 0 0 1 2'
  - 'The formal definition of $\epsilon$-NFA is exactly like NFA → The formal definition of an $\epsilon$-NFA is exactly like that of an NFA'
  - 'all red arrows are $\emptyset$ transitions → all red arrows are $\emptyset$ transitions. The $\emptyset$ self-loops on $q_1$ and $q_2$ are not drawn, to keep the figure readable'
---
## Finite Automata With Epsilon-Transitions

:::block[Definition]
- We allow for our Finite Automata to transition with empty string, i.e. $\epsilon$ transition. In other words we are allowing the NFA to make a transition without receiving an input symbol.
- We call NFA with this property $\epsilon$-NFA.
- This feature does not make our machinery any more powerful!
:::

:::problem[Example]
For the $\epsilon$-NFA below find the final state(s) the $\epsilon$-NFA will be at, given the following inputs:

1. 010
2. 011

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-01.webp" width=608 height=108 alt="An ε-NFA with states q0, q1, q2 and q3 in a row. The start arrow points to q0, and q3 is the accepting state. q0 loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: First Input]
1. **0**10
2. Upon reading **0** we will end up at $\{q_0\}$.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-02.webp" width=608 height=108 alt="The ε-NFA from the example with state q0 shaded. q0 is the start state, loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to the accepting state q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: First Input]
1. 0**1**0
2. Upon reading **1** from $\{q_0\}$ we will end up at $\{q_0, q_1\}$.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-03.webp" width=608 height=108 alt="The ε-NFA from the example with states q0 and q1 shaded. q0 is the start state, loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to the accepting state q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: First Input]
1. 01**0**
2. Upon reading **0** from $\{q_0, q_1\}$ we will end up at $\{q_0, q_2\}$.
3. Note: When we are at $q_1$ and we are presented with an input we have the option of acting on that input or taking the $\epsilon$ instead.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-04.webp" width=608 height=108 alt="The ε-NFA from the example with states q0 and q2 shaded. q0 is the start state, loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to the accepting state q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: Second Input]
1. **0**11
2. Upon reading **0** we will end up at $\{q_0\}$.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-02.webp" width=608 height=108 alt="The ε-NFA from the example with state q0 shaded. q0 is the start state, loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to the accepting state q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: Second Input]
1. 0**1**1
2. Upon reading **1** from $\{q_0\}$ we will end up at $\{q_0, q_1\}$.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-03.webp" width=608 height=108 alt="The ε-NFA from the example with states q0 and q1 shaded. q0 is the start state, loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to the accepting state q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: Second Input]
1. 01**1**
2. Upon reading **1** from $\{q_0, q_1\}$ we will end up at $\{q_0, q_1, q_3\}$.
3. Note: When we are at $q_1$ and we are presented with an input we have the option of acting on that input or taking the $\epsilon$ instead.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-05-corrected.webp" width=608 height=108 alt="The ε-NFA from the example with states q0, q1 and q3 shaded. q0 is the start state, loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to the accepting state q3 on 1, and q3 loops on 0,1."}
:::

### Formal Definition of ϵ-NFA

:::block
The formal definition of an $\epsilon$-NFA is exactly like that of an NFA, with a small change in the definition of the transition function. Hence $\epsilon$-NFA is a 5-tuple $M = (Q, \Sigma, \delta, q_0, F)$ where $\delta$ is defined as a function whose inputs are:

1. A state $q \in Q$.
2. An input symbol in $\Sigma \cup \{\epsilon\}$.
:::

### ϵ-Closure

:::block
The $\epsilon$-Closure of a state $q$ is given by following all transitions out of $q$ that are labeled $\epsilon$. However, when we get to other states by following $\epsilon$, we follow the $\epsilon$-transitions out of those states, and so on, eventually **finding every state that can be reached from** $q$ **along any path whose arcs are all labeled** $\epsilon$.
:::

### Example 1

:::problem
Find the $\epsilon$-closure of each state of the following $\epsilon$-NFA.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-01.webp" width=608 height=108 alt="An ε-NFA with states q0, q1, q2 and q3 in a row. The start arrow points to q0, and q3 is the accepting state. q0 loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to q3 on 1, and q3 loops on 0,1."}
:::

::::solution
:::steps
- $\epsilon$-closure of $q_0$: :step $\emptyset$
- $\epsilon$-closure of $q_1$: :step $\{q_2\}$
- $\epsilon$-closure of $q_2$: :step $\emptyset$
- $\epsilon$-closure of $q_3$: :step $\emptyset$
:::
::::

### Example 2

:::problem
Find the $\epsilon$-closure of each state of the following $\epsilon$-NFA.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-06.webp" width=543 height=140 alt="An ε-NFA with states q0, q1 and q2. The start arrow points to q0, and q2 is the accepting state. q0 loops on a, goes to q1 on b and goes to q2 on c. q1 loops on a, goes to q0 on epsilon and goes to q2 on b. q2 loops on a, goes to q1 on epsilon and goes to q0 on c."}
:::

::::solution
:::steps
- $\epsilon$-closure of $q_0$: :step $\emptyset$
- $\epsilon$-closure of $q_1$: :step $\{q_0\}$
- $\epsilon$-closure of $q_2$: :step $\{q_1, q_0\}$
:::
::::

### Example 3

:::problem
Find the $\epsilon$-closure of each state of the following $\epsilon$-NFA.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-07.webp" width=528 height=141 alt="An ε-NFA with states q0, q1 and q2. The start arrow points to q0, and q2 is the accepting state. q0 goes to q1 on b,epsilon and goes to q2 on c,epsilon. q1 goes to q0 on a,c,epsilon, loops on c and goes to q2 on b."}
:::

::::solution
:::steps
- $\epsilon$-closure of $q_0$: :step $\{q_1, q_2, q_0\}$
- $\epsilon$-closure of $q_1$: :step $\{q_0, q_1, q_2\}$
- $\epsilon$-closure of $q_2$: :step $\emptyset$
:::
::::

### Language of ϵ-NFA

:::block
The language of $\epsilon$-NFA consists of all the strings in $\Sigma^*$ such that **at least one** of their state expansions leads to **an accept state**. Note that when the input is traveling through the machine, for each state that has $\epsilon$ transition, we branch out by considering:

1. What if the machine reads a symbol and ignores the $\epsilon$.
2. What if the machine does not read a symbol and instead takes advantage of $\epsilon$ transition.
:::

### Theorem

:::block
The following are all equivalent:

1. DFA
2. NFA
3. $\epsilon$-NFA
:::

:::block[Note]
- By definition a DFA is an NFA and also an $\epsilon$-NFA.
- We have already shown an algorithm for converting NFA to DFA, hence if we show that we can also convert $\epsilon$-NFA to DFA the theorem is proved.
:::

### Converting ϵ-NFA to DFA

:::block
The algorithm we use for this conversion is exactly the same as the algorithm we used for the conversion of NFA to DFA. The only difference is in filling the transition table of $\epsilon$-NFA, where we also need to consider the $\epsilon$-closure of each state:

1. For a state $q$ and an input symbol $a$, we take $q$ together with the states in its $\epsilon$-closure, follow their transitions on $a$, and then add the $\epsilon$-closure of every state we reach.
2. A state is an accept state ($\star$) of the table if it is an accept state of the $\epsilon$-NFA or its $\epsilon$-closure contains one. This way the DFA also accepts the strings, such as $\epsilon$, that the $\epsilon$-NFA accepts by following $\epsilon$ transitions at the end.

Unlike the traces above, each entry therefore also lists the states that can be reached by $\epsilon$ transitions after reading the symbol.
:::

### Example 1

:::problem
Convert the following $\epsilon$-NFA to DFA.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-01.webp" width=608 height=108 alt="An ε-NFA with states q0, q1, q2 and q3 in a row. The start arrow points to q0, and q3 is the accepting state. q0 loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to q3 on 1, and q3 loops on 0,1."}
:::

::::solution[Solution: Step 1 - Transition Table for $\epsilon$-NFA]
:::steps
| $\delta$ | 0 | 1 |
| :-: | :-: | :-: |
| $\to q_0$ | $q_0$ | $\{q_0, q_1, q_2\}$ |
| :step $q_1$ | $q_2$ | $q_3$ |
| :step $q_2$ | $\emptyset$ | $q_3$ |
| :step $\star q_3$ | $q_3$ | $q_3$ |
:::
::::

::::solution[Solution: Step 2 - Transition Table for DFA]
:::steps
| $\delta$ | 0 | 1 |
| :-: | :-: | :-: |
| $\to q_0$ | $q_0$ | $\{q_0, q_1, q_2\}$ |
| :step $\{q_0, q_1, q_2\}$ | $\{q_0, q_2\}$ | $\{q_0, q_1, q_2, q_3\}$ |
| :step $\{q_0, q_2\}$ | $q_0$ | $\{q_0, q_1, q_2, q_3\}$ |
| :step $\star \{q_0, q_1, q_2, q_3\}$ | $\{q_0, q_2, q_3\}$ | $\{q_0, q_1, q_2, q_3\}$ |
| :step $\star \{q_0, q_2, q_3\}$ | $\{q_0, q_3\}$ | $\{q_0, q_1, q_2, q_3\}$ |
| :step $\star \{q_0, q_3\}$ | $\{q_0, q_3\}$ | $\{q_0, q_1, q_2, q_3\}$ |
:::
::::

:::solution[Solution: Step 3 - Transition Diagram for DFA]
::figure[DFA transition diagram.]{src="/assets/img/lectures/comp5361/lecture-10/figure-08-corrected.webp" width=515 height=252 alt="DFA with states q0, {q0,q1,q2}, {q0,q2}, {q0,q1,q2,q3}, {q0,q2,q3} and {q0,q3}. The start arrow points to q0, and the last three are accepting. q0 loops on 0 and goes to {q0,q1,q2} on 1. {q0,q1,q2} goes to {q0,q2} on 0 and to {q0,q1,q2,q3} on 1. {q0,q2} goes to q0 on 0 and to {q0,q1,q2,q3} on 1. {q0,q1,q2,q3} loops on 1 and goes to {q0,q2,q3} on 0. {q0,q2,q3} goes to {q0,q3} on 0 and to {q0,q1,q2,q3} on 1. {q0,q3} loops on 0 and goes to {q0,q1,q2,q3} on 1."}
:::

### Example 2

:::problem
Convert the following $\epsilon$-NFA to DFA.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-06.webp" width=543 height=140 alt="An ε-NFA with states q0, q1 and q2. The start arrow points to q0, and q2 is the accepting state. q0 loops on a, goes to q1 on b and goes to q2 on c. q1 loops on a, goes to q0 on epsilon and goes to q2 on b. q2 loops on a, goes to q1 on epsilon and goes to q0 on c."}
:::

::::solution[Solution: Step 1 - Transition Table for $\epsilon$-NFA]
:::steps
| $\delta$ | a | b | c |
| :-: | :-: | :-: | :-: |
| $\to q_0$ | $q_0$ | $\{q_1, q_0\}$ | $\{q_2, q_1, q_0\}$ |
| :step $q_1$ | $\{q_1, q_0\}$ | $\{q_2, q_1, q_0\}$ | $\{q_2, q_1, q_0\}$ |
| :step $\star q_2$ | $\{q_2, q_1, q_0\}$ | $\{q_2, q_1, q_0\}$ | $\{q_2, q_1, q_0\}$ |
:::
::::

::::solution[Solution: Step 2 - Transition Table for DFA]
:::steps
| $\delta$ | a | b | c |
| :-: | :-: | :-: | :-: |
| $\to q_0$ | $q_0$ | $\{q_1, q_0\}$ | $\{q_2, q_1, q_0\}$ |
| :step $\{q_0, q_1\}$ | $\{q_0, q_1\}$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ |
| :step $\star \{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ |
:::
::::

:::solution[Solution: Step 3 - Transition Diagram for DFA]
::figure[DFA transition diagram.]{src="/assets/img/lectures/comp5361/lecture-10/figure-09.webp" width=448 height=134 alt="DFA with states q0, {q0,q1} and {q0,q1,q2}. The start arrow points to q0, and {q0,q1,q2} is accepting. q0 loops on a, goes to {q0,q1} on b and goes to {q0,q1,q2} on c. {q0,q1} loops on a and goes to {q0,q1,q2} on b,c. {q0,q1,q2} loops on a,b,c."}
:::

### Example 3

:::problem
Convert the following $\epsilon$-NFA to DFA.

::figure[An example of $\epsilon$-NFA]{src="/assets/img/lectures/comp5361/lecture-10/figure-07.webp" width=528 height=141 alt="An ε-NFA with states q0, q1 and q2. The start arrow points to q0, and q2 is the accepting state. q0 goes to q1 on b,epsilon and goes to q2 on c,epsilon. q1 goes to q0 on a,c,epsilon, loops on c and goes to q2 on b."}
:::

::::solution[Solution: Step 1 - Transition Table for $\epsilon$-NFA]
:::steps
| $\delta$ | a | b | c |
| :-: | :-: | :-: | :-: |
| $\to \star q_0$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ |
| :step $\star q_1$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ |
| :step $\star q_2$ | $\emptyset$ | $\emptyset$ | $\emptyset$ |
:::
::::

::::solution[Solution: Step 2 - Transition Table for DFA]
:::steps
| $\delta$ | a | b | c |
| :-: | :-: | :-: | :-: |
| $\to \star q_0$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ |
| :step $\star \{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ | $\{q_0, q_1, q_2\}$ |
:::
::::

:::solution[Solution: Step 3 - Transition Diagram for DFA]
::figure[DFA transition diagram.]{src="/assets/img/lectures/comp5361/lecture-10/figure-10-corrected.webp" width=368 height=118 alt="DFA with states q0 and {q0,q1,q2}, both accepting. The start arrow points to q0. q0 goes to {q0,q1,q2} on a,b,c, and {q0,q1,q2} loops on a,b,c."}
:::

## Regular Expressions

:::block[Introduction]
- We have worked so far with Finite Automata to represent regular languages (a regular language is the language accepted by an FA).
- Regular Expressions are the algebraic way of denoting regular languages.
:::

### Formal Definition of Regular Expressions

:::block
We describe the regular expressions recursively as follows:

- **Basis**:
  1. The constants $\epsilon$ and $\emptyset$ are regular expressions, denoting the languages $\{\epsilon\}$ and $\emptyset$ respectively.
  2. If $a$ is any symbol then $a$ is a regular expression.
  3. A variable, usually capitalized and italic such as $L$, is a variable, representing any language.
:::

:::block[Formal Definition of Regular Expressions]
- **Induction**:
  1. If $E$ and $F$ are regular expressions, then $E + F$ is a regular expression denoting the union $(\cup)$ of $L(E)$ and $L(F)$.
  2. If $E$ and $F$ are regular expressions, then $EF$ is a regular expression denoting the concatenation of $L(E)$ and $L(F)$.
  3. If $E$ is a regular expression, then $E^*$ is a regular expression, denoting the Kleene closure of $L(E)$.
  4. If $E$ is a regular expression, then $(E)$, a parenthesized $E$, is also a regular expression denoting the same language as $E$.
:::

:::problem[Example]
Express the following languages using regular expressions.

1. $L$ is the language that consists of alternating 0’s and 1’s.
2. $L$ is the language that consists of either 1’s or 0’s in multiples of 3.
3. $L$ is the language that consists of words of length at most 5 using the English alphabet that start with $ax$.
:::

:::solution
1. $L = (\epsilon + 1)(01)^*(\epsilon + 0)$
2. $L = (000)^* + (111)^*$
3. $L = ax(\{\epsilon\} + \Sigma + \Sigma^2 + \Sigma^3)$ where $\Sigma$ is the English alphabet.
:::

### Regular Expressions: Order of Operation

:::block
1. The star operator has the highest priority! That is, it applies only to the smallest sequence of symbols to its left that is a well-formed regular expression.
2. Concatenation has the second highest order of operation.
3. Union (+) has the lowest order of operation.
:::

## Finite Automata and Regular Expressions

:::block[Reminder]
We have already shown that the following are equivalent and we covered an algorithm for their conversion.

- DFA
- NFA
- $\epsilon$-NFA

Now we want to add one more item to the list: **Regular Expressions**. Next we will cover the conversion algorithms.
:::

:::block[Finite Automata to Regular Expression]
Our conversion starts with first converting the FA to a Generalized NFA (GNFA). GNFA has the following characteristics/conditions:

1. The start state has transition arrows going to every other state but **no arrows** coming in from any other states.
2. There is only a **single accept** state, and it has arrows coming in from every other state but no arrows going to any other state. Furthermore, the accept state is not the same as the start state.
3. Except for the start and accept states, one arrow goes from every state to every other state and also from each state to itself.
:::

### GNFA Construction

:::block
- If condition 1 is not already satisfied then create a new start state and connect it to the old start state with $\epsilon$ connection.
- If condition 2 is not satisfied then create a new accept state and connect the old accept state(s) by $\epsilon$ connection to it. Turn the old accept states to non-accept states.
- If condition 3 is not satisfied for some state $q$ create *dummy* connections with $\emptyset$ transitions.
:::

:::problem[Example]
Turn the following NFA to a GNFA.

::figure[NFA diagram.]{src="/assets/img/lectures/comp5361/lecture-10/figure-11.webp" width=606 height=119 alt="NFA with states q0, q1, q2 and q3 in a row. The start arrow points to q0, and q3 is the accepting state. q0 loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: Part 1]
Condition 1 is not met, we fix it as instructed and the result will be:

::figure[NFA diagram.]{src="/assets/img/lectures/comp5361/lecture-10/figure-12.webp" width=606 height=219 alt="The NFA with a new shaded state, New Start, below q0. The start arrow now points to New Start, which goes to q0 on epsilon. The rest is unchanged: q0 loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to the accepting state q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: Part 2]
Condition 2 is not met, we fix it as instructed and the result will be:

::figure[NFA diagram.]{src="/assets/img/lectures/comp5361/lecture-10/figure-13.webp" width=629 height=217 alt="The NFA with New Start and a new shaded accepting state, New Accept, below q3. q3 is no longer accepting and goes to New Accept on epsilon. The start arrow points to New Start, which goes to q0 on epsilon. q0 loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to q3 on 1, and q3 loops on 0,1."}
:::

:::solution[Solution: Part 3]
Condition 3 is not met, we fix it as instructed and the result will be the following: (Please note that all red arrows are $\emptyset$ transitions. The $\emptyset$ self-loops on $q_1$ and $q_2$ are not drawn, to keep the figure readable.)

::figure[NFA diagram.]{src="/assets/img/lectures/comp5361/lecture-10/figure-14.webp" width=535 height=232 alt="The automaton from Part 2 with many red arrows added. Red arrows go from New Start to q1, q2, q3 and New Accept, and link q0, q1, q2 and q3 to one another and to New Accept. The empty-set self-loops on q1 and q2 are not drawn. The black transitions are unchanged: New Start goes to q0 on epsilon, q0 loops on 0,1 and goes to q1 on 1, q1 goes to q2 on 0,epsilon, q2 goes to q3 on 1, and q3 loops on 0,1 and goes to the accepting state New Accept on epsilon."}
:::

### Finite Automata to Regular Expression

:::block
Once we obtained the GNFA from the FA we perform the following to obtain the regular expression.

- Let $k$ be the number of states of GNFA.
- Replace all “,” with +.
- If $k = 2$ then the GNFA consists of a start state, an accept state, and a single arrow connecting them and labeled with regular expression $R$. Return $R$.
:::

:::block[Finite Automata to Regular Expression]
- If $k > 2$ we select any state $q_{del} \in Q$ different from $q_{start}$ and $q_{accept}$ and delete it while adding the following transitions:

  $$
  \delta(q_i, q_j) = (R_1)(R_2)^*(R_3) + (R_4)
  $$

  for $R_1 = \delta(q_i, q_{del}), R_2 = \delta(q_{del}, q_{del}), R_3 = \delta(q_{del}, q_j)$ and $R_4 = \delta(q_i, q_j)$.

- Repeat the above until you are done.
:::

:::problem[Example]
Find the regular expression of the following GNFA over $\Sigma = \{a, b\}$:

::figure[GNFA to RegEx.]{src="/assets/img/lectures/comp5361/lecture-10/figure-15.webp" width=314 height=310 alt="GNFA with states Start, q1, q2 and the accepting state accept. Start goes to q1 on a, to q2 on empty and to accept on b. q1 loops on b, goes to q2 on aa and goes to accept on ba. q2 loops on a, goes to q1 on b and goes to accept on a."}
:::

:::solution[Solution: Part 1]
In this step we will remove $q_1$ and perform the algorithm to obtain the new transitions.

::figure[GNFA to RegEx.]{src="/assets/img/lectures/comp5361/lecture-10/figure-16.webp" width=314 height=224 alt="The GNFA without q1, with states Start, q2 and accept. Black arrows: Start to accept on b, Start to q2 on empty, q2 to accept on a, and a loop on q2 labelled a. New blue arrows: Start to accept on (a)(b*)(ba), Start to q2 on (a)b*(aa), q2 to accept on (b)b*(ba), and a loop on q2 labelled (b)b*aa."}
:::

:::solution[Solution: Part 2]
In this step we will just simplify the previous diagram and we have:

::figure[GNFA to RegEx.]{src="/assets/img/lectures/comp5361/lecture-10/figure-17.webp" width=314 height=191 alt="The simplified GNFA with states Start, q2 and accept. Start goes to accept on b+ab*ba and to q2 on empty+ab*aa. q2 loops on a+bb*aa and goes to accept on a+bb*ba."}
:::

:::solution[Solution: Part 3]
In this step we will remove $q_2$ and perform the algorithm to obtain the new transitions.

::figure[GNFA to RegEx.]{src="/assets/img/lectures/comp5361/lecture-10/figure-18.webp" width=314 height=97 alt="The GNFA without q2, with only Start and accept. A black arrow from Start to accept is labelled b+ab*ba, and a new blue arrow from Start to accept is labelled (ab*aa)(a+bb*aa)*(a+bb*ba)."}
:::

:::solution[Solution: Part 4]
In this step we will just simplify the previous diagram and we have:

::figure[GNFA to RegEx.]{src="/assets/img/lectures/comp5361/lecture-10/figure-19.webp" width=471 height=79 alt="The final GNFA: a single arrow from Start to the accepting state accept, labelled (b+ab*ba)+((ab*aa)(a+bb*aa)*(a+bb*ba))."}

Note that our algorithm is finished at this point and the regular expression is given on the transition above.
:::

### Regular Expression to ϵ-NFA

:::block
The idea here is to perform the reverse of what we had for the previous conversion. We will introduce a few *building blocks* that you will use a combination of to *translate* your regular expression into an $\epsilon$-NFA.
:::

:::block[Building Block: Part 1]
The following Automaton is our block for $\epsilon$.

::figure[Building block.]{src="/assets/img/lectures/comp5361/lecture-10/figure-20.webp" width=328 height=81 alt="Two unlabelled states: the start state goes to an accepting state on epsilon."}
:::

:::block[Building Block: Part 2]
The following Automaton is our block for $\emptyset$.

::figure[Building block.]{src="/assets/img/lectures/comp5361/lecture-10/figure-21.webp" width=328 height=81 alt="Two unlabelled states, a start state and an accepting state, with no transition between them."}
:::

:::block[Building Block: Part 3]
The following Automaton is our block for any symbol $a$ in $\Sigma$.

::figure[Building block.]{src="/assets/img/lectures/comp5361/lecture-10/figure-22.webp" width=328 height=81 alt="Two unlabelled states: the start state goes to an accepting state on a."}
:::

:::block[Building Block: Part 4]
For any 2 regular expressions $R$ and $E$, we build $R + E$ as follows:

1. We first create a new start state and connect it to the start state of $R$ and $E$ with $\epsilon$ connections.
2. We then create a new accept state and connect the accept state(s) of $R$ and $E$ to it with $\epsilon$ connections.
:::

:::block[Building Block: Part 4]
Below we will demonstrate a pictorial representation of the block mentioned above.

::figure[Building block.]{src="/assets/img/lectures/comp5361/lecture-10/figure-23.webp" width=471 height=157 alt="Before: boxes R and E, each with a Start state and an Accept state. After: a new Start state has epsilon arrows to the old start states of R and E, and the old accept states of R and E have epsilon arrows to a new Accept state. The old states are no longer marked as start or accepting."}
:::

:::block[Building Block: Part 5]
For any 2 regular expressions $R$ and $E$, we build $RE$ as follows:

1. We first use $\epsilon$ connections to connect the accept state(s) of $R$ to the start state of $E$.
2. We then turn the accept state(s) of $R$ to non-accept state(s).
:::

:::block[Building Block: Part 5]
Below we will demonstrate a pictorial representation of the block mentioned above.

::figure[Building block.]{src="/assets/img/lectures/comp5361/lecture-10/figure-24.webp" width=471 height=173 alt="Before: boxes R and E, each with a Start state and an Accept state. After: R keeps its Start state, and its old accept state, no longer accepting, has an epsilon arrow to the old start state of E, which keeps its Accept state."}
:::

:::block[Building Block: Part 6]
For any regular expression $R$, we build $R^*$ as follows:

1. We first create a new start state, which is also an accept state, and connect it to the start state of $R$ with an $\epsilon$ connection.
2. We then use $\epsilon$ connections to connect the accept state(s) of $R$ back to the start state of $R$.
:::

:::block[Building Block: Part 6]
Below we will demonstrate a pictorial representation of the block mentioned above.

::figure[Building block.]{src="/assets/img/lectures/comp5361/lecture-10/figure-25-corrected.webp" width=528 height=87 alt="Before: box R with a Start state and an Accept state. After: a new Start state outside the box, which is also an accept state, has an epsilon arrow to the old start state of R, which is no longer the start state. The Accept state of R has an epsilon arrow back to that old start state."}
:::

:::problem[Example]
Build an NFA for the following regular expression:

$$
R = (00 + 11)^*1
$$
:::
