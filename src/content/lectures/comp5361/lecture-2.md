---
corrections:
  - 'If compound proposition is false → If a compound proposition is false'
  - 'variables that their truth assignment depend on → variables whose truth assignment depends on'
  - 'are predicate, they → are predicates, they'
  - 'A function is dependent on → A function that is dependent on'
  - 'is called propositional function → is called a propositional function'
  - 'becomes a proposition. becomes a proposition → becomes a proposition'
  - 'truth values of the $Q(1, 2)$ → truth values of $Q(1, 2)$'
  - 'for all element domain of discourse → for all elements in the domain of discourse'
  - 'existsat → exists at'
  - 'element in domain of discourse → element in the domain of discourse'
  - 'case of universal quantifier → case of the universal quantifier'
  - 'case of existential quantifier it will be conjunction → case of the existential quantifier it will be a conjunction'
  - '0(mod2) → 0 \pmod{2}'
  - 'Lets generalize → Let’s generalize'
---
## Propositional Equivalences

### Definition

- A compound proposition that is always true, no matter what the truth values of the propositional variables that occur in it, is called a **tautology**.
- A compound proposition that is always false is called a **contradiction**.
- A compound proposition that is neither a tautology nor a contradiction is called a **contingency**.
- Compound propositions that have the same truth values in all possible cases are called **logically equivalent**. The compound propositions $p$ and $q$ are called logically equivalent if $p \leftrightarrow q$ is a tautology.

### Examples

1. Show that $[(p \lor q) \land (p \to r) \land (q \to r)] \to r$ is a tautology.
2. Show that $p \land \neg p$ is a contradiction.
3. Show that $\neg(p \lor q)$ and $\neg p \land \neg q$ are logically equivalent by 2 different methods.
4. Show that $\neg(p \to q)$ and $p \land \neg q$ are logically equivalent using the logical equivalence tables.

### Definition

- A compound proposition is **satisfiable** if there is an assignment of truth values to its variables that makes it true.
- If a compound proposition is false for all assignments of truth values to its variables, the compound proposition is **unsatisfiable**. Unsatisfiable iff the negation is a tautology.

### Examples

1. Show that $(p \lor \neg q) \land (q \lor \neg r) \land (r \lor \neg p)$ is satisfiable, i.e. find a solution.
2. Show that $(p \lor \neg q) \land (q \lor \neg r) \land (r \lor \neg p) \land (p \lor q \lor r) \land (\neg p \lor \neg q \lor \neg r)$ is unsatisfiable.

## Predicates and Quantifiers

### Predicates

:::block[Definition]
Statements involving **variables** whose truth assignment depends on the value of the variable are **predicates**, they are a property of the variable. A function that is dependent on a variable that verifies the value of the predicate is called a **propositional function**. If the variables in a propositional function are assigned values, the resulting statement becomes a **proposition**.
:::

:::problem[Example]
Let $Q(x, y)$ denote the statement $x = y + 3$. Identify:

1. The variables.
2. The predicate.
3. The propositional function.

What are the truth values of $Q(1, 2)$ and $Q(3, 0)$?
:::

### Quantifiers

:::block[Definition]
**Quantification**: It expresses the extent to which a predicate is true over a range of elements.

- **Universal Quantifier**<sup>a</sup> $\forall$: Indicates that a predicate is true for **all** elements in the **domain of discourse**<sup>b</sup>.
- **Existential Quantifier** $\exists$: Indicates that there exists **at least one** element in the **domain of discourse** for which the predicate is true.
- **Uniqueness Quantifier** $\exists!$: Indicates that there exists **exactly one** element in the **domain of discourse** for which the predicate is true.
:::

:::aside
<sup>a</sup>Quantifiers have the highest order of operations

<sup>b</sup>Also called universe of discourse or domain
:::

### Universal Quantifier

Key phrases that translate to $\forall$:

- for all
- for every
- all of
- for each
- given any
- for arbitrary
- for any

### Existential Quantifier

Key phrases that translate to $\exists$:

- there exists
- for some
- for at least one
- there is

### Uniqueness Quantifier

Key phrases that translate to $\exists!$:

- there exists exactly one
- for exactly one
- there is one and only one
- there is exactly one

### Watch out...

:::block[Empty domains of discourse and universal quantifier]
If the domain is empty, then $\forall xP(x)$ is **true** for any propositional function $P(x)$ because there are no elements $x$ in the domain for which $P(x)$ is false.
:::

:::block[Empty domains of discourse and existential quantifier]
If the domain is empty, then $\exists xQ(x)$ is **false** whenever $Q(x)$ is a propositional function because when the domain is empty, there can be no element $x$ in the domain for which $Q(x)$ is true. In this case, by similar logic, $\exists!xQ(x)$ is **false** whenever $Q(x)$ is a propositional function.
:::

### Quantifiers with Restricted Domains

:::block[Definition]
- Domains of quantifiers can be restricted by indicating a condition a variable must satisfy right after the quantifier.
- The restrictions can be replaced by logical statements.
  - In the case of the universal quantifier it will be a conditional statement.
  - In the case of the existential quantifier it will be a conjunction.
:::

### Examples

What do the following statements mean, where the domain in each case consists of the real numbers? Rewrite each case so they do not include any restrictions.

1. $\forall x, x < 0(x^2 > 0)$
2. $\forall y, y = 0(y^3 = 0)$
3. $\exists z, z > 0(z^2 = 2)$

### Definition

- **Bound Variable:** When a quantifier is used on the variable, we say that this occurrence of the variable is bound.
- **Free Variable:** An occurrence of a variable that is not bound by a quantifier or set equal to a particular value is said to be free.
- **Scope:** The part of a logical expression to which a quantifier is applied is called the scope of this quantifier.

### Example

Identify the bound variable, free variable, and the scope of the bound variable in the following examples:

1. $\exists x(x + y = 1)$
2. $\exists x(x > 0 \land x \equiv 0 \pmod{2}) \lor \forall x(x < 0)$
3. $\forall y(y = 0 \to y^3 = 0) \land \exists z(z > 0 \land z^2 = 2)$

### Negating Quantified Expressions

:::block[Rules]
- $\neg\forall xP(x) \equiv \exists x\neg P(x)$
- $\neg\exists xQ(x) \equiv \forall x\neg Q(x)$
:::

### Examples

Negate the following statements:

1. There is an honest politician.
2. All Canadians love hockey.
3. $\forall x(x^2 > x)$
4. $\exists x(x^2 = 2)$

### Translating from English into Logical Expressions

:::problem[Example]
Translate the following sentence into logical expressions:\
*Every student in this class has studied calculus.*
:::

::::solution
:::steps
**Step.1:** For every student in this class, that student has studied calculus.

::step

**Step.2:** For every student $x$ in this class, $x$ has studied calculus.
:::
::::

### Example Continues

:::block[Caution]
At some point you need to decide about the domain of discourse!
:::

- Domain: All students in the classroom. :answer[We are done!]
- Domain: All people. :answer[For every person $x$, if person $x$ is a student in this class then $x$ has studied calculus.]

Let’s generalize with a two-variable quantifier!

### Translating from English into Logical Expressions

:::problem[Example]
Translate the following sentence into logical expressions:\
*Some student in this class has visited Spain.*
:::

::::solution
:::steps
**Step.1:** There is a student $x$ in this class with the property that $x$ (the student) has visited Spain.

::step

**Step.2:** Decide on the domain.
:::
::::

:::problem[Example]
Translate the following sentence into logical expressions:\
*Every student in this class has visited either Canada or Mexico.*
:::

::::solution
:::steps
**Step.1:** For every $x$ in this class, $x$ has the property that $x$ has visited Mexico or $x$ has visited Canada.

::step

**Step.2:** Decide on the domain.
:::
::::
