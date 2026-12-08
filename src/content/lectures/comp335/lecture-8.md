---
corrections:
  - 'left most → leftmost'
  - 'right most → rightmost'
  - 'Remove nullable variables unit productions → Remove nullable variables and unit productions'
  - 'Transform the following grammars into CNF → Transform the following grammar into CNF'
  - 'by a production that leads to exactly 2 variables → by productions that lead to exactly 2 variables'
---
## Derivation Trees

:::problem[Question 1]
Let $G$ be:

$$
\begin{aligned}
S &\to I|S + S|S \times S|(S) && (1) \\
I &\to a|b|Ia|Ib|I0|I1 && (2)
\end{aligned}
$$

1. Show the leftmost derivation of $a \times (a + b000)$ and draw its derivation tree.
2. Show the rightmost derivation of $a \times (a + b000)$ and draw its derivation tree.
:::

## Simplifications of Context-Free Grammars

:::block[Recipe]
1. Remove nullable variables and $\lambda$-productions
2. Remove Unit-productions
   - Remove repeated productions.
3. Remove Useless productions
   - Find every variable that produces strings with only terminals and keep them.
   - Find all the variables that are reachable from $S$ and keep them.
:::

:::problem[Question 1]
Simplify the following grammar:

$$
\begin{aligned}
S &\to XYX && (1) \\
X &\to 0X|\lambda && (2) \\
Y &\to 1Y|1 && (3)
\end{aligned}
$$
:::

:::problem[Question 2]
Simplify the following grammar:

$$
\begin{aligned}
S &\to 0A0|1B1|B0B && (1) \\
A &\to C && (2) \\
B &\to S|A && (3) \\
C &\to S|\lambda && (4)
\end{aligned}
$$
:::

:::problem[Question 3]
Simplify the following grammar:

$$
\begin{aligned}
S &\to XaY|Wb && (1) \\
X &\to aXb|\lambda && (2) \\
Y &\to cY|\lambda && (3) \\
W &\to aWc|Z && (4) \\
Z &\to bZ|\lambda && (5)
\end{aligned}
$$
:::

## Chomsky Normal Form

:::block[Recipe]
1. Remove nullable variables and unit productions.
2. For every terminal $t$ add a rule $T \to t$ and replace all occurrences of $t$ with $T$.
3. Replace each production that leads to 3 or more variables by productions that lead to exactly 2 variables via introducing new variables.
:::

:::problem[Question 1]
Transform the following grammar into CNF:

$$
\begin{aligned}
S &\to XYX && (1) \\
X &\to 0X|\lambda && (2) \\
Y &\to 1Y|1 && (3)
\end{aligned}
$$
:::

:::problem[Question 2]
Transform the following grammar into CNF:

$$
\begin{aligned}
S &\to 0A0|1B1|B0B && (1) \\
A &\to C && (2) \\
B &\to S|A && (3) \\
C &\to S|\lambda && (4)
\end{aligned}
$$
:::

:::problem[Question 3]
Transform the following grammar into CNF:

$$
\begin{aligned}
S &\to XaY|Wb && (1) \\
X &\to aXb|\lambda && (2) \\
Y &\to cY|\lambda && (3) \\
W &\to aWc|Z && (4) \\
Z &\to bZ|\lambda && (5)
\end{aligned}
$$
:::
