---
corrections:
  - '2 more unique → 2 or more unique'
  - 'insure → ensure'
  - 'right most → rightmost'
---
## Proving Ambiguity

::::block[Recipe]
Show that there are 2 or more *unique* parse trees for a string $w$ in the language. In order to ensure uniqueness, use either leftmost derivation or rightmost derivation<sup>a</sup>.

:::aside
<sup>a</sup>This [PDF](https://www.semanticscholar.org/paper/04bbc01bd4ee9b0b46c481be089549a91165e721) provides a good source for further tips on this topic.
:::
::::

### Leftmost Derivation vs Rightmost Derivation

:::problem[Question 1]
Do the leftmost derivation and rightmost derivation parse trees for the string *aba* in the following grammar lead to the same parse tree?

$$
S \to SS|a|b
$$
:::

## Ambiguous Grammars

### Derivation Trees

:::problem[Question 1]
1. Show that the following grammar is ambiguous.
2. Give an unambiguous grammar with the same language.

$$
\begin{aligned}
S &\to A|B \\
A &\to 0S|\lambda \\
B &\to 1S|\lambda
\end{aligned}
$$
:::

:::problem[Question 2]
1. Show that the following grammar is ambiguous.
2. Give an unambiguous grammar with the same language.

$$
S \to S1 \mid 00S1 \mid 1
$$
:::
