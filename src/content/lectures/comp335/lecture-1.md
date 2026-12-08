---
corrections:
  - 'the followings → the following'
  - 'not define at 0 → not defined at 0'
  - 'Question 3 are equivalence → Question 3 are equivalence relations'
  - 'lets rename → let''s rename'
  - 'Hence, $n^2 + 1 = 2k + 1$ i.e. it is odd → Hence, $n^2 = 2k - 1$, i.e. it is odd'
  - 'have show the proof → have shown the proof'
---
## General Information

- **Focus of the Tutorials**: The focus of the tutorials will be on problem solving. The problems presented in the tutorials will usually be similar to the ones you will see on your assignments, so you would have an easier time with the assignments.

## Questions

### Question 1 (Sets)

:::problem
Prove the following, using the set identities.

$$
\overline{A \cup (B \cap C)} = (\overline{C} \cup \overline{B}) \cap \overline{A}
$$
:::

::::solution
:::steps
$$
\text{(LHS)} \quad \overline{A \cup (B \cap C)} \quad = \tag{1}
$$

::step

$$
\text{DeMorgan's Laws} \quad \overline{A} \cap \overline{(B \cap C)} \quad = \tag{2}
$$

::step

$$
\text{Commutative law} \quad \overline{(B \cap C)} \cap \overline{A} \quad = \tag{3}
$$

::step

$$
\text{DeMorgan's Laws} \quad (\overline{B} \cup \overline{C}) \cap \overline{A} \quad = \tag{4}
$$

::step

$$
\text{Commutative law} \quad (\overline{C} \cup \overline{B}) \cap \overline{A} \quad \text{(RHS)} \tag{5}
$$
:::
::::

### Question 2 (Functions)

:::problem
Determine whether the following are total functions or partial functions:

1. $f: \mathbb{R} \to \mathbb{R}, f(x) = \frac{1}{x}$
2. $f: \mathbb{R} \to \mathbb{R}, f(x) = x^2$
3. $f: \mathbb{N} \to \mathbb{R}, f(x) = \sqrt{x}$
4. $f: \mathbb{R} \to \mathbb{R}, f(x) = \sqrt[5]{x} + 1$
:::

::::solution
:::steps
1. It is not a total function since it is not defined at 0, hence not covering the whole domain.
2. :step It is a total function since it is defined on all points of the domain.
3. :step It is a total function since it is defined on all points of the domain.
4. :step It is a total function since it is defined on all points of the domain.
:::
::::

### Question 3 (Relations)

:::problem
Let $A$ be the set $\{1, 2, 3, 4\}$. Which ordered pairs are in the relation:

1. $R = \{(a, b)|a \text{ divides } b\}$
2. $R = \{(a, b)|a \le b\}$
3. $R = \{(a, b)|a > b\}$
4. $R = \{(a, b)|a = b \lor a = -b\}$
5. $R = \{(a, b)|a = b\}$
:::

::::solution
:::steps
1. $\{(1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 4), (3, 3), (4, 4)\}$
2. :step $\{(1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4)\}$
3. :step $\{(4, 3), (4, 2), (4, 1), (3, 2), (3, 1), (2, 1)\}$
4. :step $\{(1, 1), (2, 2), (3, 3), (4, 4)\}$
5. :step $\{(1, 1), (2, 2), (3, 3), (4, 4)\}$
:::
::::

### Question 4 (Relations)

:::problem
1. Which of the relations in Question 3 are reflexive?
2. Which of the relations in Question 3 are symmetric?
3. Which of the relations in Question 3 are antisymmetric?
4. Which of the relations in Question 3 are transitive?
5. Which of the relations in Question 3 are equivalence relations?
:::

::::solution
:::steps
1. Relations: $\{1, 2, 4, 5\}$
2. :step Relations: $\{4, 5\}$
3. :step Relations: $\{1, 2, 3, 4, 5\}$
4. :step Relations: $\{1, 2, 3, 4, 5\}$
5. :step Relations: $\{4, 5\}$
:::
::::

### Question 5 (Proofs)

:::problem
Prove that the following four statements are equivalent:

1. $n^2$ is odd.
2. $1 - n$ is even.
3. $n^3$ is odd.
4. $n^2 + 1$ is even.
:::

:::solution
It is enough to show:

$$
\begin{aligned}
1^{st} \ \text{Statement} &\to 2^{nd} \ \text{Statement} \\
2^{nd} \ \text{Statement} &\to 3^{rd} \ \text{Statement} \\
3^{rd} \ \text{Statement} &\to 4^{th} \ \text{Statement} \\
4^{th} \ \text{Statement} &\to 1^{st} \ \text{Statement}
\end{aligned}
$$
:::

:::solution[Solution: Part (1)]
In this part we aim to prove, given that $n^2$ is odd then $1 - n$ is even.

**Proof by Contraposition**: Assume $1 - n$ is odd, we need to prove $n^2$ is even. Since $1 - n$ is odd we can write it as $2k + 1$ for some $k \in \mathbb{Z}$. Therefore we have:

$$
\begin{aligned}
1 - n &= 2k + 1 && (1) \\
n &= 2(-k) && (2) \\
n^2 &= 4k^2 && (3) \\
 &= 2(2k^2) && (4)
\end{aligned}
$$

Equation 4 shows that $n^2$ is a multiple of 2 and hence even.
:::

:::solution[Solution: Part (2)]
In this part we show the proof for: “If $1 - n$ is even then $n^3$ is odd”.

**Direct Proof**: Assume $1 - n$ is even, hence it can be written as $2k$ for some $k \in \mathbb{Z}$. Therefore, $n = 2(-k) + 1$, i.e. $n$ is odd. For simplicity, let's rename $-k$ to $q$. We then have:

$$
\begin{aligned}
n &= 2q + 1 && (1) \\
n^3 &= (2q + 1)^3 && (2) \\
 &= 8q^3 + 12q^2 + 6q + 1 && (3) \\
 &= 2(4q^3 + 6q^2 + 3q) + 1 && (4)
\end{aligned}
$$

Equation 4 shows that $n^3$ is odd, and hence our proof is completed for this part.
:::

:::solution[Solution: Part (3)]
In this part we will prove that $n^2 + 1$ is even given that $n^3$ is odd. We first prove the following lemma which will be helpful to prove the statement.

**Lemma**: If $n^3$ is odd then $n$ is odd.

**Proof by Contraposition**: Assume $n$ is even, we need to show that $n^3$ is even. Since $n$ is even, it can be written as $2k$ for some $k \in \mathbb{Z}$. Then $n^3 = 8k^3 = 2(4k^3)$, which shows $n^3$ is even.

Now that we have the lemma, we will prove the statement as follows:

**Direct Proof**: Since $n^3$ is odd, then by the lemma we have $n$ is odd. Hence we can write $n$ as $2t + 1$ for some $t \in \mathbb{Z}$. We now have:

$$
\begin{aligned}
n^2 + 1 &= (2t + 1)^2 + 1 && (1) \\
 &= 4t^2 + 4t + 2 && (2) \\
 &= 2(2t^2 + 2t + 1) && (3)
\end{aligned}
$$

Equation 3 shows that $n^2 + 1$ is even and that the proof for this part is completed.
:::

:::solution[Solution: Part (4)]
In this part we need to show $n^2$ is odd given that $n^2 + 1$ is even.

**Direct Proof**: Assume $n^2 + 1$ is even, we need to show that $n^2$ is odd. Since $n^2 + 1$ is even, it can be written as $2k$ for some $k \in \mathbb{Z}$. Hence, $n^2 = 2k - 1$, i.e. it is odd and therefore the proof is completed.

Now that we have shown the proof for all 4 parts, we can conclude that the 4 statements given by the problem are all equivalent.
:::
