---
corrections:
  - 'the followings → the following'
  - 'All student in the class → All students in the class'
  - 'is an argument that the conclusion → is an argument in which the conclusion'
  - 'reasoning which lead to → reasoning which leads to'
  - 'Also called premise → Also called premises'
  - 'Check weather → Check whether'
  - 'Leads to the conclusion → Lead to the conclusion'
  - 'an example of fallacy of → an example of the fallacy of'
  - 'for some $f$, $P$, and $Q$ → for some $P$ and $Q$'
---
## Nested Quantifiers

:::block[Definition]
The case where one quantifier is within the scope of another quantifier.
:::

### Examples

Assuming the domain of discourse is $\mathbb{R}$, translate the following to plain English:

1. $\forall x\forall y(x + y = y + x)$
2. $\forall x\exists y(x + y = 0)$
3. $\forall x\forall y\forall z(x + (y + z) = (x + y) + z)$
4. $\forall x\forall y((x > 0) \land (y < 0) \to (xy < 0))$

### Caution

:::block[Order matters...]
- Be careful with the order of existential and universal quantifiers!
- Quantifiers of the same kind can interchange places.
:::

### Example

- $\forall x\forall y\exists z(x + y = z)$
   - :answer[True]
- $\exists z\forall x\forall y(x + y = z)$
   - :answer[False]

### Translation to English

- Translate the statement, $\forall x(C(x) \lor \exists y(C(y) \land F(x, y)))$ where:
   - $C(x)$: $x$ has a computer
   - $F(x, y)$: $x$ and $y$ are friends
- Translate the statement, $\exists x\forall y\forall z((F(x, y) \land F(x, z) \land (y \neq z)) \to \neg F(y, z))$ where:
   - $F(x, y)$: $x$ and $y$ are friends
   - Domain: All students in the class

### Translate from English

Translate the following into logical expressions:

- If a person is female and is a parent, then this person is someone’s mother.
- Everyone has exactly one best friend.

### Negating Nested Quantifiers

:::block[Recursive Negation]
Statements involving nested quantifiers can be negated by successively applying the rules for negating statements involving a single quantifier.
:::

### Example

Negate the following statement:

$$
\exists w\forall a\exists f(P(w, f) \land Q(f, a))
$$

for some $P$ and $Q$.

## Rules of Inference

### Definition

- **Argument:** An argument is a sequence of statements that end with a conclusion.
- **Valid Argument:** A valid argument is an argument in which the conclusion, or final statement of the argument, follows from the **truth** of the preceding statements<sup>1</sup>.
- **Fallacy:** An incorrect way of reasoning which leads to invalid arguments.

:::aside
<sup>1</sup>Also called premises
:::

### Example

Check whether the following argument is valid or not.

$$
\begin{aligned}
p \to q \\
p \\
\hline
\therefore q
\end{aligned}
$$

### Rules of Inference for Propositional Logic

:::block[The most important rule of all time]
The tautology $(p \land (p \to q)) \to q$ is the basis of the rule of inference called modus ponens, or the law of detachment.
:::

- **Modus tollens:** $(\neg q \land (p \to q)) \to \neg p$
- **Hypothetical syllogism:** $((p \to q) \land (q \to r)) \to (p \to r)$
- **Disjunctive syllogism:** $((p \lor q) \land \neg p) \to q$
- **Addition:** $p \to (p \lor q)$
- **Simplification:** $(p \land q) \to p$
- **Conjunction:** $((p) \land (q)) \to (p \land q)$
- **Resolution:** $((p \lor q) \land (\neg p \lor r)) \to (q \lor r)$

### Examples

State which rule of inference is the basis of the following arguments:

1. It is below freezing now. Therefore, it is either below freezing or raining now.
   - **Rule:** :answer[Addition]
   - :answer[$p \to (p \lor q)$]
2. It is below freezing and raining now. Therefore, it is below freezing now.
   - **Rule:** :answer[Simplification]
   - :answer[$(p \land q) \to p$]
3. If it rains today, then we will not have a barbecue today. If we do not have a barbecue today, then we will have a barbecue tomorrow. Therefore, if it rains today, then we will have a barbecue tomorrow.
   - **Rule:** :answer[Hypothetical syllogism]
   - :answer[$((p \to q) \land (q \to r)) \to (p \to r)$]

Show that the premises:

1. It is not sunny this afternoon and it is colder than yesterday.
2. We will go swimming only if it is sunny.
3. If we do not go swimming, then we will take a canoe trip.
4. If we take a canoe trip, then we will be home by sunset.

Lead to the conclusion: We will be home by sunset.

Show that the premises:

1. If you send me an e-mail message, then I will finish writing the program.
2. If you do not send me an e-mail message, then I will go to sleep early.
3. If I go to sleep early, then I will wake up feeling refreshed.

Lead to the conclusion: If I do not finish writing the program, then I will wake up feeling refreshed.

### Fallacies

:::block[Definition]
- **Affirming the conclusion:** Happens when we treat the proposition $((p \to q) \land q) \to p$ as a tautology.
- **Denying the hypothesis:** Happens when we treat the proposition $((p \to q) \land \neg p) \to \neg q$ as a tautology.
:::

### Examples

In the examples below indicate whether the argument is valid or not. If not, what type of fallacy is being observed?

1. If you do every problem in this book, then you will learn discrete mathematics. You learned discrete mathematics. Therefore, you did every problem in this book.
   - :answer[The argument is invalid and it is an example of the fallacy of affirming the conclusion.]
2. If you do every problem in this book, then you will learn discrete mathematics. You did not do every problem in the book. Hence, you did not learn discrete mathematics.
   - :answer[The argument is invalid and it is an example of the fallacy of denying the hypothesis.]

### Rules of Inference for Quantified Statements

- **Universal instantiation**: $\forall xP(x) \to P(c)$
- **Universal generalization**: $P(c)$ for an arbitrary $c \to \forall xP(x)$
- **Existential instantiation**: $\exists xP(x) \to P(c)$ for some element $c$
- **Existential generalization**: $P(c)$ for some element $c \to \exists xP(x)$

### Examples

Show that the following arguments are valid:

1. - Everyone in this discrete mathematics class has taken a course in computer science.
   - Marla is a student in this class.
   - Therefore, Marla has taken a course in computer science.
2. - A student in this class has not read the book.
   - Everyone in this class passed the first exam.
   - Therefore, someone who passed the first exam has not read the book.

### Combining Rules of Inference for Propositions and Quantified Statements

- **Universal modus ponens**: $[(\forall x(P(x) \to Q(x))) \land (P(a))] \to Q(a)$
- **Universal modus tollens**: $[(\forall x(P(x) \to Q(x))) \land (\neg Q(a))] \to \neg P(a)$

### Examples

Show the following argument is valid:

- For all positive integers $n$, if $n$ is greater than 4, then $n^2$ is less than $2^n$.
- We can conclude, $100^2 < 2^{100}$.
