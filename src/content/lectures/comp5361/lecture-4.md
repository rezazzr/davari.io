---
corrections:
  - 'Lemma: Lemma is → Lemma: A lemma is'
  - 'Counter Example → Counterexample'
  - 'It let us proceed → It lets us proceed'
  - 'heavily simply → heavily simplify'
  - 'also called and example → also called an example'
  - 'constrcutive → constructive'
  - 'Practise → Practice'
  - 'for somek → for some $k$'
  - 'for somee → for some $e$'
  - 'we can write is as → we can write it as'
  - 'neither $x$ or $y$ → neither $x$ nor $y$'
  - 'the larges possible → the largest possible'
  - 'the followings → the following'
  - 'considering the Equation 5, we reach to the conclusion → considering Equation 5, we reach the conclusion'
  - '$\neg p \lor$ Addition: 6 → $\neg p \lor q$ Addition: 6'
  - 'Conjunction: 7, 8 → Conjunction: 7, 9'
  - 'lets rename → let''s rename'
  - 'Hence, $n^2 + 1 = 2k + 1$ → Hence, $n^2 = 2k - 1$'
  - 'have show the proof → have shown the proof'
  - 'for an arbitrary c → for the same c'
  - 'this case has been covered by $y = 3$ in the previous cases, hence WLOG we can conclude that there is no solution in this case → the values $y \le 2$ have been covered by $y = 3$ in the previous cases (WLOG), and $y = 3$ gives $3^4 + 3^4 = 162 \neq 100$. Hence, there is no solution in this case'
  - 'Now if we subtract Equations 1 and 4 we would have → Now, combining $m \le \sqrt{n}$ from Equation 1 with $\sqrt{n} < k + 1$ from Equation 4 gives $m < k + 1$, and since $m$ and $k$ are integers'
---
## Introduction to Proofs

### Definition

- **Theorem**: A theorem is a statement that can be shown to be true and is reserved for a statement that is considered at least somewhat important.
- **Propositions**: Propositions are theorems with less importance.
- **Proof**: Demonstrates whether a statement (theorem) is true.
- **Axioms**: Axioms or postulates are statements we assume to be true.
- **Lemma**: A lemma is a less important theorem that is helpful in the proof of other results.
- **Corollary**: A corollary is a theorem that can be established directly from a theorem that has been proved.
- **Conjecture**: A conjecture is a statement that is being proposed to be a true statement.

### Direct Proofs

:::block[Strategy]
In a direct proof of a conditional statement $p \to q$:

1. Assume that $p$ is true.
2. Take advantage of rules of inference.
3. Show that $q$ must also be true.
:::

:::problem[Example]
Give a direct proof of the theorem “If $n$ is an odd integer, then $n^2$ is odd.”
:::

### Proof by Contraposition

:::block[Strategy]
Instead of proving $p \to q$, prove its contrapositive, $\neg q \to \neg p$ (since they are equivalent).

1. Assume $\neg q$ is true.
2. Take advantage of rules of inference.
3. Show that $\neg p$ must also be true.
:::

:::problem[Example]
Prove that if $n$ is an integer and $3n + 2$ is odd, then $n$ is odd.
:::

### Vacuous Proofs

:::block[Caution]
While proving $p \to q$ if you realize $p$ is false then you can conclude the statement.
:::

:::problem[Example]
Show that the proposition $P(0)$ is true, where $P(n)$ is “If $n > 1$, then $n^2 > n$” and the domain consists of all integers.
:::

### Trivial Proofs

:::block[Caution]
While proving $p \to q$ if we can show $q$ is true then you can conclude the statement.
:::

:::problem[Example]
Let $P(n)$ be “If $a$ and $b$ are positive integers with $a \ge b$, then $a^n \ge b^n$” where the domain consists of all non-negative integers. Show that $P(0)$ is true.
:::

### Proofs by Contradiction

:::block[Strategy]
Suppose we want to prove that a statement $p$ is true.

1. Find a contradiction $q$ such that $\neg p \to q$ is true.
2. Since $q$ is false and $\neg p \to q$ is true, then $\neg p$ is false.
3. Conclude $p$ is true.

Contradiction $q$ is usually of the form $r \land \neg r$ for some proposition $r$.
:::

:::problem[Example]
1. Show that at least four of any 22 days must fall on the same day of the week.
2. Prove that $\sqrt{2}$ is irrational.
3. Prove if $3n + 2$ is odd, then $n$ is odd.
:::

### Proofs of Equivalence

:::block[Strategy]
In order to prove a statement of the form $p \leftrightarrow q$ we need to:

1. Show $p \to q$ is true.
2. Show $q \to p$ is true.
:::

:::problem[Example]
Prove the theorem “If $n$ is an integer, then $n$ is odd if and only if $n^2$ is odd.”
:::

### Counterexample

:::block[Strategy]
In order to prove a statement of the form $\forall xP(x)$ is false, you can find a $c$ for which $P(c)$ is false.
:::

:::problem[Example]
Show that the statement “Every positive integer is the sum of the squares of two integers” is false.
:::

### Watch Out for Mistakes

:::block[One important fallacy]
Many incorrect arguments are based on a fallacy called **begging the question**. This fallacy occurs when one or more steps of a proof are based on the truth of the statement being proved. In other words, this fallacy arises when a statement is proved using itself, or a statement equivalent to it. That is why this fallacy is also called **circular reasoning**.
:::

## Proof Methods and Strategy

### Exhaustive Proof and Proof by Cases

:::block[Idea]
It is based on the following tautology:

$$
[(p_1 \lor p_2 \lor \cdots \lor p_n) \to q] \leftrightarrow [(p_1 \to q) \land (p_2 \to q) \land \cdots \land (p_n \to q)]
$$

It lets us proceed with the proof with extra assumptions!
:::

:::problem[Example]
1. Prove that $(n + 1)^3 \ge 3^n$ if $n$ is a positive integer with $n \le 4$.
2. Prove that if $n$ is an integer, then $n^2 \ge n$.
:::

### Caution

:::block[WLOG]
We assert that by proving one case of a theorem, no additional argument is required to prove other specified cases. That is, other cases follow by making straightforward changes to the argument, or by filling in some straightforward initial step.
:::

:::block[Danger]
Although this will heavily simplify the proofs involving proof by cases, an incorrect use of it will lead to an invalid proof. Be very careful with this statement!
:::

### Existence Proofs

:::block[Definition]
A proof of the form $\exists xP(x)$ is called an existence proof.
:::

:::block[Strategies]
- **Constructive proof**: The proof can be given by finding an element (also called an example or a witness) for which the statement is true.
- **Non-constructive proof**: You do not look for an example but rather approach the problem using other methods discussed earlier. One common method of giving non-constructive proof is proof by contradiction.
:::

### Examples

1. A Constructive Existence Proof:
   - Show that there is a positive integer that can be written as the sum of cubes of positive integers in two different ways.
   - :answer[$1729 = 10^3 + 9^3 = 12^3 + 1^3$]
2. A Nonconstructive Existence Proof:
   - Show that there exist irrational numbers $x$ and $y$ such that $x^y$ is rational.
   - *Hint:* $\sqrt{2}$

### Uniqueness Proofs

:::block[Definition]
A proof of the form $\exists x(P(x) \land \forall y(y \neq x \to \neg P(y)))$ is called a uniqueness proof.
:::

:::block[Strategies]
To prove a statement of this type we need to show that an element with this property exists and that no other element has this property. The two parts of a uniqueness proof are:

- **Existence**: We show that an element $x$ with the desired property exists.
- **Uniqueness**: We show that if $y \neq x$, then $y$ does not have the desired property.
:::

### Examples

:::problem[Question]
Show that if $a$ and $b$ are real numbers and $a \neq 0$, then there is a unique real number $r$ such that $ar + b = 0$.
:::

::::solution
:::steps
- **Existence**: We note that $r = \frac{-b}{a}$ is a solution of $ar + b = 0$ i.e. a real number $r$ exists for which $ar + b = 0$.
- :step **Uniqueness**: suppose that $s$ is a real number such that $as + b = 0$. Then we have:

  $$
  \begin{aligned}
  ar + b &= as + b \\
  ar &= as \\
  r &= s
  \end{aligned}
  $$
:::
::::

## Practice Questions

:::problem[Question 1]
Use rules of inference to show that if $\forall x(P(x) \to Q(x))$, $\forall x(Q(x) \to R(x))$, and $\exists x(\neg R(x))$ are true, then $\exists x(\neg P(x))$ is true.
:::

:::solution
$$
\begin{aligned}
\forall x(P(x) \to Q(x)) & && \text{Given by the problem} && (1) \\
\forall x(Q(x) \to R(x)) & && \text{Given by the problem} && (2) \\
\exists x(\neg R(x)) & && \text{Given by the problem} && (3) \\
\neg(R(c)) & \quad \text{for some } c && \text{Existential Instantiation: 3} && (4) \\
Q(c) \to R(c) & \quad \text{for the same } c && \text{Universal Instantiation: 2} && (5) \\
\neg(Q(c)) & \quad \text{for some } c && \text{Modus Tollens: 4,5} && (6) \\
P(c) \to Q(c) & \quad \text{for the same } c && \text{Universal Instantiation: 1} && (7) \\
\neg(P(c)) & \quad \text{for some } c && \text{Modus Tollens: 7,6} && (8) \\
\exists x(\neg P(x)) & && \text{Existential Generalization: 8} && (9) \\
\hline
\therefore \exists x(\neg P(x)) & && \text{By: 9} && (10)
\end{aligned}
$$
:::

:::problem[Question 2]
Give a direct proof of: “If $x$ is an odd integer and $y$ is an even integer, then $x + y$ is odd.”
:::

:::solution
**Direct Proof**: Assume $x$ is an odd integer and $y$ is an even integer, we need to show that $x + y$ is odd. By our assumption we have:

$$
\begin{aligned}
x &= 2k + 1 \quad \text{for some } k \in \mathbb{Z} && (1) \\
y &= 2e \quad \text{for some } e \in \mathbb{Z} && (2) \\
x + y &= 2k + 1 + 2e && (3) \\
&= 2(k + e) + 1 && (4) \\
&\phantom{=} \therefore x + y \quad \text{is odd} && (5)
\end{aligned}
$$

Note that in Equation 4 $k + e$ is just an integer and can be renamed to some $k'$, hence showing that $x + y$ has the form of an odd integer.
:::

:::problem[Question 3]
Give a proof by contradiction of: “If $n$ is an odd integer, then $n^2$ is odd.”
:::

:::solution
**Proof by Contradiction:** Given that $n$ is an odd integer, assume $n^2$ is not odd i.e. it is even. We have:

$$
\begin{aligned}
n &= 2k + 1 \ \text{for some } k \in \mathbb{Z} && (1) \\
n^2 &= 2e \ \text{for some } e \in \mathbb{Z} && (2)
\end{aligned}
$$

Now using Equation 1, we have:

$$
\begin{aligned}
n^2 &= (2k + 1)^2 && (3) \\
&= 4k^2 + 4k + 1 && (4) \\
&= 2(2k^2 + 2k) + 1 && (5)
\end{aligned}
$$

Equation 5 shows $n^2$ is odd which is in contradiction with Equation 2. Hence, our assumption was false, i.e. $n^2$ must be odd.
:::

:::problem[Question 4]
Give an indirect proof of: “If $x$ is an odd integer, then $x + 2$ is odd.”
:::

:::solution
**Proof by Contraposition**: Assume $x + 2$ is not odd (it is even), we need to show that $x$ is even. Since $x + 2$ is even, we can write it as $2k$ for some $k \in \mathbb{Z}$. Therefore we have:

$$
\begin{aligned}
x &= 2k - 2 && (1) \\
&= 2(k - 1) && (2)
\end{aligned}
$$

The second equation shows that $x$ is even, hence we reached our desired conclusion.
:::

:::problem[Question 5]
Use a proof by cases to show that there are no solutions in positive integers to the equation $x^4 + y^4 = 100$.
:::

:::solution
**Proof by Cases**: Note that neither $x$ nor $y$ can be greater than 3 (since $4^4 = 256 > 100$). Hence, we only need to search for solutions among $\{0, 1, 2, 3\}$.

**Case 1:** $x = 0$, in this case $y$ needs to be as large as possible, $y = 3$ provides $81 \neq 100$ hence, there is no solution in this case.

**Case 2:** $x = 1$, even when $y$ attains the largest possible value, the left side of the equation is still smaller than the right side ($82 \neq 100$) hence, there is no solution in this case.

**Case 3:** $x = 2$, again with the same reasoning as above cases we can see that the left side of the equation will always be smaller than the right side. Hence, there is no solution in this case.

**Case 4:** $x = 3$, the values $y \le 2$ have been covered by $y = 3$ in the previous cases (WLOG), and $y = 3$ gives $3^4 + 3^4 = 162 \neq 100$. Hence, there is no solution in this case.
:::

:::problem[Question 6]
Prove that given a non-negative integer $n$, there is a unique non-negative integer $m$, such that $m^2 \le n < (m + 1)^2$.
:::

:::solution
Since this is a uniqueness proof, we need to show the following:

- Existence
- Uniqueness

We first show the existence of such $m$.

**Existence**: Let $m$ be $\lfloor \sqrt{n} \rfloor$, then:

$$
\begin{aligned}
m &\le \sqrt{n} < m + 1 && (1) \\
\therefore m^2 &\le n < (m + 1)^2 && (2)
\end{aligned}
$$

Now we attempt to show the uniqueness of the solution.

**Uniqueness**: Assume $\exists k \neq m$, WLOG we can also assume $m \ge k$, such that:

$$
\begin{aligned}
k^2 &\le n < (k + 1)^2 && (3) \\
k &\le \sqrt{n} < k + 1 && (4)
\end{aligned}
$$

Now, combining $m \le \sqrt{n}$ from Equation 1 with $\sqrt{n} < k + 1$ from Equation 4 gives $m < k + 1$, and since $m$ and $k$ are integers:

$$
m - k \le 0 \tag{5}
$$

Since $m \ge k$ then $m - k \ge 0$, considering Equation 5, we reach the conclusion:

$$
\begin{aligned}
m - k &= 0 \\
m &= k
\end{aligned}
$$

Hence, the solution is unique.
:::

:::problem[Question 7]
For each of the premise-conclusion pairs below, give a valid step-by-step argument (proof) along with the name of the inference rule used in each step.

1. Premise: $\{\neg p \lor q \to r, s \lor \neg q, \neg t, p \to t, \neg p \land r \to \neg s\}$, conclusion: $\neg q$.
2. Premise: $\{\neg p \to r \land \neg s, t \to s, u \to \neg p, \neg w, u \lor w\}$, conclusion: $\neg t \lor w$.
3. Premise: $\{p \lor q, q \to r, p \land s \to t, \neg r, \neg q \to u \land s\}$, conclusion: $t$.
:::

:::solution[Solution: Question 7.1]
$$
\begin{aligned}
\neg p \lor q \to r & \quad \text{Given by the problem} && (1) \\
s \lor \neg q & \quad \text{Given by the problem} && (2) \\
\neg t & \quad \text{Given by the problem} && (3) \\
p \to t & \quad \text{Given by the problem} && (4) \\
\neg p \land r \to \neg s & \quad \text{Given by the problem} && (5) \\
\neg p & \quad \text{Modus Tollens: } 3, 4 && (6) \\
\neg p \lor q & \quad \text{Addition: } 6 && (7) \\
r & \quad \text{Modus Ponens: } 1, 7 && (8) \\
\neg p \land r & \quad \text{Conjunction: } 6, 8 && (9) \\
\neg s & \quad \text{Modus Ponens: } 9, 5 && (10) \\
\neg q & \quad \text{Disjunctive Syllogism: } 10, 2 && (11) \\
\hline
\therefore \neg q & \quad \text{By: } 11 && (12)
\end{aligned}
$$
:::

:::solution[Solution: Question 7.2]
$$
\begin{aligned}
\neg p \to r \land \neg s & \quad \text{Given by the problem} && (1) \\
t \to s & \quad \text{Given by the problem} && (2) \\
u \to \neg p & \quad \text{Given by the problem} && (3) \\
\neg w & \quad \text{Given by the problem} && (4) \\
u \lor w & \quad \text{Given by the problem} && (5) \\
u & \quad \text{Disjunctive Syllogism: } 4, 5 && (6) \\
\neg p & \quad \text{Modus Ponens: } 3, 6 && (7) \\
r \land \neg s & \quad \text{Modus Ponens: } 7, 1 && (8) \\
\neg s & \quad \text{Simplification: } 8 && (9) \\
\neg t & \quad \text{Modus Tollens: } 9, 2 && (10) \\
\neg t \lor w & \quad \text{Addition: } 10 && (11) \\
\hline
\therefore \neg t \lor w & \quad \text{By: } 11 && (12)
\end{aligned}
$$
:::

:::solution[Solution: Question 7.3]
$$
\begin{aligned}
p \lor q & \quad \text{Given by the problem} && (1) \\
q \to r & \quad \text{Given by the problem} && (2) \\
p \land s \to t & \quad \text{Given by the problem} && (3) \\
\neg r & \quad \text{Given by the problem} && (4) \\
\neg q \to u \land s & \quad \text{Given by the problem} && (5) \\
\neg q & \quad \text{Modus Tollens: } 2, 4 && (6) \\
p & \quad \text{Disjunctive Syllogism: } 6, 1 && (7) \\
u \land s & \quad \text{Modus Ponens: } 5, 6 && (8) \\
s & \quad \text{Simplification: } 8 && (9) \\
p \land s & \quad \text{Conjunction: } 7, 9 && (10) \\
t & \quad \text{Modus Ponens: } 10, 3 && (11) \\
\hline
\therefore t & \quad \text{By: } 11 && (12)
\end{aligned}
$$
:::

:::problem[Question 8]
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

**Direct Proof:** Since $n^3$ is odd, then by the lemma we have $n$ is odd. Hence we can write $n$ as $2t + 1$ for some $t \in \mathbb{Z}$. We now have:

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

:::problem[Question 9]
Consider the statement concerning integers “If $m + n$ is even, then $m - n$ is even.”

1. Give a direct proof of the statement.
2. Give a proof by contraposition of the statement.
3. Prove the statement by contradiction.
:::

:::solution[Solution: Part (1)]
**Direct Proof**: Assume $m + n$ is even, we need to show $m - n$ is even. Since $m + n$ is even we have the following cases:

**Case 1:** Both $m$ and $n$ are even: Then in this case, $m - n$ would also be even as the subtraction of two even numbers is even.

**Case 2:** Both $m$ and $n$ are odd: Then in this case, $m - n$ would be even as the subtraction of two odd numbers is even.

We have proved the desired result for all cases, hence the proof is completed.
:::

:::solution[Solution: Part (2)]
**Proof by Contraposition**: Assume $m - n$ is odd, we need to show that $m + n$ is also odd. Since $m - n$ is odd we have that $m$ and $n$ are a pair of odd and even, i.e. one is odd and the other is even. The addition of an odd and even integer is odd, i.e. $m + n$ is odd. Hence, we reached the desired result and this concludes the proof for this case.
:::

:::solution[Solution: Part (3)]
**Proof by Contradiction**: Assume $m + n$ is even and $m - n$ is odd. Sum of an odd and an even integer is odd. Hence if we add $m + n$ and $m - n$ we should have an odd integer. However, $m + n + m - n = 2m$, i.e. an even integer. Hence we reached a contradiction in this case, which means our original assumption was false, i.e. $m - n$ must be even.
:::
