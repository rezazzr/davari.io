import { siteAssets } from "@/lib/routes";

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

function lecture(
  course: string,
  number: number,
  file: string,
  subtitle: string
): CourseResource {
  return {
    name: `Lecture ${number}`,
    subtitle,
    url: siteAssets.teaching(course, file),
  };
}

export const courses: Course[] = [
  {
    slug: "comp335",
    name: "COMP-335: Introduction to Theoretical Computer Science",
    university: "Concordia University",
    term: "Fall 2019",
    slides: [
      lecture("comp335", 1, "comp335_tutorial1.pdf", "This lecture covers examples from Sets, Functions, Relations, and Proof Techniques."),
      lecture("comp335", 2, "comp335_tutorial2.pdf", "This lecture covers examples from Regular Languages and DFA's."),
      lecture("comp335", 3, "comp335_tutorial3.pdf", "This lecture covers examples from conversion of NFA's to DFA's."),
      lecture("comp335", 4, "comp335_tutorial4.pdf", "This lecture covers examples from Regular Expressions (RegEx) and conversion of FA's to RegEx."),
      lecture("comp335", 5, "comp335_tutorial5.pdf", "This lecture covers examples from conversion of RegEx and NFA to CFG as well as Regular Grammers to NFA."),
      lecture("comp335", 6, "comp335_tutorial6.pdf", "This lecture covers examples from Pumping Lemma on Regular Languages."),
      lecture("comp335", 7, "comp335_tutorial7.pdf", "This lecture covers examples from Context Free Grammars."),
      lecture("comp335", 8, "comp335_tutorial8.pdf", "This lecture covers examples from Parse Trees (Left Most and Right Most), Simplification of CFGs, and Chomsky Normal forms."),
      lecture("comp335", 9, "comp335_tutorial9.pdf", "This lecture covers examples from Ambiguous Grammars and their disambiguation."),
      lecture("comp335", 10, "comp335_tutorial10.pdf", "This lecture covers examples from Pushdown Automata design."),
      lecture("comp335", 11, "comp335_tutorial11.pdf", "This lecture covers examples from conversions of CFGs to PDAs."),
      lecture("comp335", 12, "comp335_tutorial12.pdf", "This lecture covers examples of Pumping Lemma for CFG."),
      lecture("comp335", 13, "comp335_tutorial13.pdf", "This lecture covers examples from Turing Machines."),
    ],
  },
  {
    slug: "comp5361",
    name: "COMP-5361: Discrete Structures and Formal Languages",
    university: "Concordia University",
    term: "Winter 2019",
    hasProgrammingAssignments: true,
    slides: [
      lecture("comp5361", 1, "Intro_to_python.pdf", "This lecture covers the basics of python programming language. Note that you are required to submit your programming assignments as an ipython notebook by using Google Colab."),
      lecture("comp5361", 2, "Tutorial-2.pdf", "This lecture covers Propositional Equivalences, Predicates, and Quantifiers."),
      lecture("comp5361", 3, "Tutorial-3.pdf", "This lecture covers Nested Quantifiers and Rules of Inference."),
      lecture("comp5361", 4, "Tutorial-4.pdf", "This lecture covers an Introduction to Proofs and Proof Methods and Strategies."),
      lecture("comp5361", 5, "Tutorial-5.pdf", "This lecture covers an Introduction to Set Theory and Set Operations."),
      lecture("comp5361", 6, "Tutorial-6.pdf", "This lecture covers an Introduction to Functions."),
      lecture("comp5361", 7, "Tutorial-7.pdf", "This lecture covers the Relations and Their Properties, Closures of Relations, Equivalence Relations, and Partial Orderings."),
      lecture("comp5361", 8, "Tutorial-8.pdf", "This lecture covers an introduction to Regular Languages and Deterministic Finite Automata (DFA)."),
      lecture("comp5361", 9, "Tutorial-9.pdf", "This lecture covers an introduction to Nondeterministic Finite Automata (NFA) and the equivalence of NFA and DFA."),
      lecture("comp5361", 10, "Tutorial-10.pdf", "This lecture covers Epsilon-NFA, Epsilon-Closure, conversion of Epsilon-NFA to DFA, Regular Expressions, Generalized NFA, and conversions between Automata and Regular Expressions."),
    ],
    assignments: [
      {
        name: "Assignment 1",
        url: siteAssets.teaching(
          "comp5361",
          "assignments/Programming_Assignment1_Comp5361.zip"
        ),
        subtitle: "Due: February, 27th, 2019",
      },
      {
        name: "Assignment 2",
        url: siteAssets.teaching(
          "comp5361",
          "assignments/Programming_Assignment2_Comp5361.pdf"
        ),
        subtitle: "Due: April, 1st, 2019",
      },
    ],
  },
];

export function getCourseBySlug(slug: string): Course | undefined {
  return courses.find((course) => course.slug === slug);
}
