---
corrections:
  - 'Two set A and B → Two sets A and B'
  - 'Q(x), and (x), where → Q(x), and R(x), where'
  - 'Are two sets → Are the two sets'
---
## Introduction to Sets

### Sets

:::block[Definition]
A **set** is an unordered collection of objects, called **elements** or **members** of the set. A set is said to **contain** its elements. We write $a \in A$ to denote that $a$ is an element of the set $A$. The notation $a \notin A$ denotes that $a$ is not an element of the set $A$.
:::

It is common for sets to be denoted using uppercase letters. Lowercase letters are usually used to denote elements of sets.

:::block[Definition]
Two sets are **equal** if and only if they have the same elements. Therefore, if $A$ and $B$ are sets, then $A$ and $B$ are equal if and only if $\forall x(x \in A \leftrightarrow x \in B)$. We write $A = B$ if $A$ and $B$ are equal sets.
:::

:::block[Definition]
- **Empty/Null Set**: It is a set that has no elements, denoted by $\emptyset$ or $\{\}$.
- **Singleton Set**: It is a set containing only one element.
:::

:::block[Definition]
- **Subset**: The set $A$ is a subset of $B$ if and only if every element of $A$ is also an element of $B$. We use the notation $A \subseteq B$ to indicate that $A$ is a subset of the set $B$.
- **Proper Subset**: The set $A$ is a proper subset of $B$ ($A \subset B$) if and only if $A$ is a subset of $B$ and there exists an element $x$ of $B$ that is not an element of $A$. i.e.

$$
\forall x(x \in A \to x \in B) \land \exists x(x \in B \land x \notin A)
$$
:::

:::block[Strategies]
- **$A$ Subset of $B$**: Show that if $x$ belongs to $A$ then $x$ also belongs to $B$.
- **$A$ Not Subset of $B$**: Find a single $x \in A$ such that $x \notin B$.
:::

:::block[Definition]
**Equality**: Two sets $A$ and $B$ are equal if and only if $A$ is a subset of $B$ and $B$ is a subset of $A$.
:::

:::block[Definition]
- **Finite Set**: Let $S$ be a set. If there are exactly $n$ distinct elements in $S$ where $n$ is a nonnegative integer, we say that $S$ is a finite set and that $n$ is the cardinality of $S$. The cardinality of $S$ is denoted by $|S|$.
- **Infinite Set**: A set that is not finite is said to be infinite.
:::

:::block[Definition]
- **Power Set**: The power set of a set $S$ is the set of all subsets of the set $S$. The power set of $S$ is denoted by $\mathcal{P}(S)$. If a set has $n$ elements, then its power set has $2^n$ elements.
:::

**Example 1** What is the power set of the set $\{0, 1, 2\}$?

**Example 2** What is the power set of the empty set? What is the power set of the set $\{\emptyset\}$?

:::block[Definition]
**Cartesian product**: The Cartesian product of two sets $A$ and $B$, denoted by $A \times B$, is the set of all ordered pairs $(a, b)$, where $a \in A$ and $b \in B$, i.e.

$$
A \times B = \{(a, b)|a \in A \land b \in B\}
$$
:::

Given sets $A = \{1, 2\}$, $B = \{a, b, c\}$, and $C = \{0, 1, 2\}$,

**Example 1** What is the Cartesian product $A \times B$?

**Example 2** What is the Cartesian product $B \times A$?

**Example 3** What is the Cartesian product $A \times B \times C$?

:::block[Definition]
**Relation**: A subset $R$ of the Cartesian product $A \times B$ is called a **relation** from the set $A$ to the set $B$. The elements of $R$ are ordered pairs, where the first element belongs to $A$ and the second to $B$. A relation from a set $A$ to itself is called a relation on $A$.
:::

:::block[Definition]
**Truth Set**: The truth set of the statement $P$ is the set of elements $x$ in a domain $D$ for which $P(x)$ is true. The truth set of $P(x)$ is denoted by $\{x \in D|P(x)\}$.
:::

:::problem[Example]
What are the truth sets of the predicates $P(x)$, $Q(x)$, and $R(x)$, where the domain is the set of integers and $P(x)$ is “$|x| = 1$,” $Q(x)$ is “$x^2 = 2$,” and $R(x)$ is “$|x| = x$.”
:::

## Set Operations

:::block[Definition]
- **Union**: Let $A$ and $B$ be sets. The union of the sets $A$ and $B$, denoted by $A \cup B$, is the set that contains those elements that are either in $A$ or in $B$, or in both.
- **Intersection**: Let $A$ and $B$ be sets. The intersection of the sets $A$ and $B$, denoted by $A \cap B$, is the set containing those elements in both $A$ and $B$.
- **Disjoint**: Two sets are called disjoint if their intersection is the empty set.
:::

:::problem[Example]
**Example 1:** What is the union of the sets $\{1, 3, 5\}$ and $\{1, 2, 3\}$?

**Example 2:** What is the intersection of the sets $\{1, 3, 5\}$ and $\{1, 2, 3\}$?

**Example 3:** Are the two sets $A = \{1, 3, 5, 7, 9\}$ and $B = \{2, 4, 6, 8, 10\}$ disjoint?
:::

:::block[Definition]
- **Difference**: Let $A$ and $B$ be sets. The difference of $A$ and $B$, denoted by $A - B$ or $A\backslash B$, is the set containing those elements that are in $A$ but not in $B$.
- **Complement**: Let $U$ be the universal set. The complement of the set $A$, denoted by $\overline{A}$, is the complement of $A$ with respect to $U$. Therefore, the complement of the set $A$ is $U - A$.
:::

:::problem[Example]
**Example 1:** What is the difference of the sets $\{1, 3, 5\}$ and $\{1, 2, 3\}$?

**Example 2:** Let $A$ be the set of positive integers greater than 10 (with universal set the set of all positive integers). What is $\overline{A}$?
:::

### Set Identities

$$
\begin{aligned}
A \cap U = A &\quad \text{Identity law} && (1) \\
A \cup \emptyset = A &\quad \text{Identity law} && (2) \\
A \cup U = U &\quad \text{Domination law} && (3) \\
A \cap \emptyset = \emptyset &\quad \text{Domination law} && (4) \\
A \cap A = A &\quad \text{Idempotent law} && (5) \\
A \cup A = A &\quad \text{Idempotent law} && (6) \\
\overline{(\overline{A})} = A &\quad \text{Complementation law} && (7) \\
A \cup B = B \cup A &\quad \text{Commutative law} && (8)
\end{aligned}
$$

$$
\begin{aligned}
A \cap (B \cap C) = (A \cap B) \cap C &\quad \text{Associative law} && (9) \\
A \cup (B \cap C) = (A \cup B) \cap (A \cup C) &\quad \text{Distributive law} && (10) \\
A \cap (B \cup C) = (A \cap B) \cup (A \cap C) &\quad \text{Distributive law} && (11) \\
\overline{A \cap B} = \overline{A} \cup \overline{B} &\quad \text{De Morgan's law} && (12) \\
\overline{A \cup B} = \overline{A} \cap \overline{B} &\quad \text{De Morgan's law} && (13) \\
A \cup (A \cap B) = A &\quad \text{Absorption law} && (14) \\
A \cap (A \cup B) = A &\quad \text{Absorption law} && (15) \\
A \cup \overline{A} = U &\quad \text{Complement law} && (16) \\
A \cap \overline{A} = \emptyset &\quad \text{Complement law} && (17)
\end{aligned}
$$

### Questions

:::problem[Question 1]
Prove that $\overline{A \cap B} = \overline{A} \cup \overline{B}$.
:::

:::problem[Question 2]
Use set builder notation and logical equivalences to prove Question 1.
:::

:::problem[Question 3]
Prove that $A \cap (B \cup C) = (A \cap B) \cup (A \cap C)$.
:::

:::problem[Question 4]
Use a membership table to prove Question 3.
:::

:::problem[Question 5]
Prove the following, using the set identities.

$$
\overline{A \cup (B \cap C)} = (\overline{C} \cup \overline{B}) \cap \overline{A}
$$
:::
