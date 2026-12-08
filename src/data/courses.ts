export interface CourseResource {
  name: string;
  subtitle: string;
  url: string;
}

export interface Course {
  slug: string;
  name: string;
  university: string;
  term: string;
  slides: CourseResource[];
  assignments?: CourseResource[];
  hasProgrammingAssignments?: boolean;
}

const slideSource =
  "https://github.com/rezazzr/davari.io/raw/master/_data/slide_pdf_files";

function lecture(
  number: number,
  file: string,
  subtitle: string
): CourseResource {
  return {
    name: `Lecture ${number}`,
    subtitle,
    url: `${slideSource}/${file}`,
  };
}

export const courses: Course[] = [
  {
    slug: "comp335",
    name: "COMP-335: Introduction to Theoretical Computer Science",
    university: "Concordia University",
    term: "Fall 2019",
    slides: [
      lecture(1, "comp335_tutorial1.pdf", "This lecture covers examples from Sets, Functions, Relations, and Proof Techniques."),
      lecture(2, "comp335_tutorial2.pdf", "This lecture covers examples from Regular Languages and DFA's."),
      lecture(3, "comp335_tutorial3.pdf", "This lecture covers examples from conversion of NFA's to DFA's."),
      lecture(4, "comp335_tutorial4.pdf", "This lecture covers examples from Regular Expressions (RegEx) and conversion of FA's to RegEx."),
      lecture(5, "comp335_tutorial5.pdf", "This lecture covers examples from conversion of RegEx and NFA to CFG as well as Regular Grammers to NFA."),
      lecture(6, "comp335_tutorial6.pdf", "This lecture covers examples from Pumping Lemma on Regular Languages."),
      lecture(7, "comp335_tutorial7.pdf", "This lecture covers examples from Context Free Grammars."),
      lecture(8, "comp335_tutorial8.pdf", "This lecture covers examples from Parse Trees (Left Most and Right Most), Simplification of CFGs, and Chomsky Normal forms."),
      lecture(9, "comp335_tutorial9.pdf", "This lecture covers examples from Ambiguous Grammars and their disambiguation."),
      lecture(10, "comp335_tutorial10.pdf", "This lecture covers examples from Pushdown Automata design."),
      lecture(11, "comp335_tutorial11.pdf", "This lecture covers examples from conversions of CFGs to PDAs."),
      lecture(12, "comp335_tutorial12.pdf", "This lecture covers examples of Pumping Lemma for CFG."),
      lecture(13, "comp335_tutorial13.pdf", "This lecture covers examples from Turing Machines."),
    ],
  },
  {
    slug: "comp5361",
    name: "COMP-5361: Discrete Structures and Formal Languages",
    university: "Concordia University",
    term: "Winter 2019",
    hasProgrammingAssignments: true,
    slides: [
      lecture(1, "Intro_to_python.pdf", "This lecture covers the basics of python programming language. Note that you are required to submit your programming assignments as an ipython notebook by using Google Colab."),
      lecture(2, "Tutorial-2.pdf", "This lecture covers Propositional Equivalences, Predicates, and Quantifiers."),
      lecture(3, "Tutorial-3.pdf", "This lecture covers Nested Quantifiers and Rules of Inference."),
      lecture(4, "Tutorial-4.pdf", "This lecture covers an Introduction to Proofs and Proof Methods and Strategies."),
      lecture(5, "Tutorial-5.pdf", "This lecture covers an Introduction to Set Theory and Set Operations."),
      lecture(6, "Tutorial-6.pdf", "This lecture covers an Introduction to Functions."),
      lecture(7, "Tutorial-7.pdf", "This lecture covers the Relations and Their Properties, Closures of Relations, Equivalence Relations, and Partial Orderings."),
      lecture(8, "Tutorial-8.pdf", "This lecture covers an introduction to Regular Languages and Deterministic Finite Automata (DFA)."),
      lecture(9, "Tutorial-9.pdf", "This lecture covers an introduction to Nondeterministic Finite Automata (NFA) and the equivalence of NFA and DFA."),
      lecture(10, "Tutorial-10.pdf", "This lecture covers Epsilon-NFA, Epsilon-Closure, conversion of Epsilon-NFA to DFA, Regular Expressions, Generalized NFA, and conversions between Automata and Regular Expressions."),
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
