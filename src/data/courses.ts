export interface CourseResource {
  name: string;
  subtitle: string;
  url: string;
}

export interface Course {
  slug: string;
  name: string;
  link: string;
  university: string;
  term: string;
  slides: CourseResource[];
  assignments?: CourseResource[];
  hasProgrammingAssignments?: boolean;
}

export const courses: Course[] = [
  {
    slug: "comp335",
    name: "COMP-335: Introduction to Theoretical Computer Science",
    link: "/teaching/comp335",
    university: "Concordia University",
    term: "Fall 2019",
    slides: [
      { name: "Lecture 1", subtitle: "This lecture covers examples from Sets, Functions, Relations, and Proof Techniques.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial1.pdf" },
      { name: "Lecture 2", subtitle: "This lecture covers examples from Regular Languages and DFA's.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial2.pdf" },
      { name: "Lecture 3", subtitle: "This lecture covers examples from conversion of NFA's to DFA's.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial3.pdf" },
      { name: "Lecture 4", subtitle: "This lecture covers examples from Regular Expressions (RegEx) and conversion of FA's to RegEx.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial4.pdf" },
      { name: "Lecture 5", subtitle: "This lecture covers examples from conversion of RegEx and NFA to CFG as well as Regular Grammers to NFA.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial5.pdf" },
      { name: "Lecture 6", subtitle: "This lecture covers examples from Pumping Lemma on Regular Languages.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial6.pdf" },
      { name: "Lecture 7", subtitle: "This lecture covers examples from Context Free Grammars.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial7.pdf" },
      { name: "Lecture 8", subtitle: "This lecture covers examples from Parse Trees (Left Most and Right Most), Simplification of CFGs, and Chomsky Normal forms.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial8.pdf" },
      { name: "Lecture 9", subtitle: "This lecture covers examples from Ambiguous Grammars and their disambiguation.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial9.pdf" },
      { name: "Lecture 10", subtitle: "This lecture covers examples from Pushdown Automata design.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial10.pdf" },
      { name: "Lecture 11", subtitle: "This lecture covers examples from conversions of CFGs to PDAs.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial11.pdf" },
      { name: "Lecture 12", subtitle: "This lecture covers examples of Pumping Lemma for CFG.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial12.pdf" },
      { name: "Lecture 13", subtitle: "This lecture covers examples from Turing Machines.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/comp335_tutorial13.pdf" },
    ],
  },
  {
    slug: "comp5361",
    name: "COMP-5361: Discrete Structures and Formal Languages",
    link: "/teaching/comp5361",
    university: "Concordia University",
    term: "Winter 2019",
    hasProgrammingAssignments: true,
    slides: [
      { name: "Lecture 1", subtitle: "This lecture covers the basics of python programming language. Note that you are required to submit your programming assignments as an ipython notebook by using Google Colab.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Intro_to_python.pdf" },
      { name: "Lecture 2", subtitle: "This lecture covers Propositional Equivalences, Predicates, and Quantifiers.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-2.pdf" },
      { name: "Lecture 3", subtitle: "This lecture covers Nested Quantifiers and Rules of Inference.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-3.pdf" },
      { name: "Lecture 4", subtitle: "This lecture covers an Introduction to Proofs and Proof Methods and Strategies.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-4.pdf" },
      { name: "Lecture 5", subtitle: "This lecture covers an Introduction to Set Theory and Set Operations.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-5.pdf" },
      { name: "Lecture 6", subtitle: "This lecture covers an Introduction to Functions.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-6.pdf" },
      { name: "Lecture 7", subtitle: "This lecture covers the Relations and Their Properties, Closures of Relations, Equivalence Relations, and Partial Orderings.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-7.pdf" },
      { name: "Lecture 8", subtitle: "This lecture covers an introduction to Regular Languages and Deterministic Finite Automata (DFA).", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-8.pdf" },
      { name: "Lecture 9", subtitle: "This lecture covers an introduction to Nondeterministic Finite Automata (NFA) and the equivalence of NFA and DFA.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-9.pdf" },
      { name: "Lecture 10", subtitle: "This lecture covers Epsilon-NFA, Epsilon-Closure, conversion of Epsilon-NFA to DFA, Regular Expressions, Generalized NFA, and conversions between Automata and Regular Expressions.", url: "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files/Tutorial-10.pdf" },
    ],
    assignments: [
      {
        name: "Assignment 1",
        url: "https://raw.githubusercontent.com/rezazzr/rezazzr.github.io/master/_data/assignmnet_files/Programming_Assignment1_Comp5361.zip",
        subtitle: "Due: February, 27th, 2019",
      },
      {
        name: "Assignment 2",
        url: "https://raw.githubusercontent.com/rezazzr/rezazzr.github.io/master/_data/assignmnet_files/Programming_Assignment2_Comp5361.pdf",
        subtitle: "Due: April, 1st, 2019",
      },
    ],
  },
];

export function getCourseBySlug(slug: string): Course | undefined {
  return courses.find((course) => course.slug === slug);
}
