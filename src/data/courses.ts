import { siteAssets } from "@/lib/routes";

export interface CourseResource {
  name: string;
  subtitle: string;
  url: string;
}

export interface Lecture {
  number: number;
  slug: string;
  title: string;
  summary: string;
}

export interface Course {
  slug: string;
  code: string;
  name: string;
  university: string;
  term: string;
  lectures: Lecture[];
  assignments?: CourseResource[];
  hasProgrammingAssignments?: boolean;
}

/**
 * Each lecture page lives in src/content/lectures/<course>/lecture-<number>.md. The slides it
 * was made from are kept, unpublished, in docs/source-slides/<course>/.
 */
function lecture(number: number, title: string, summary: string): Lecture {
  return { number, slug: `lecture-${number}`, title, summary };
}

export const courses: Course[] = [
  {
    slug: "comp335",
    code: "COMP-335",
    name: "COMP-335: Introduction to Theoretical Computer Science",
    university: "Concordia University",
    term: "Fall 2019",
    lectures: [
      lecture(1, "Sets, Functions, Relations and Proofs", "This lecture covers examples from Sets, Functions, Relations, and Proof Techniques."),
      lecture(2, "Languages and DFAs", "This lecture covers examples from Regular Languages and DFAs."),
      lecture(3, "NFA to DFA Conversion", "This lecture covers examples from conversion of NFAs to DFAs."),
      lecture(4, "Regular Expressions and Finite Automata", "This lecture covers examples from Regular Expressions (RegEx) and conversion of FAs to RegEx."),
      lecture(5, "RegEx, NFAs and Grammars", "This lecture covers examples from conversion of RegEx and NFA to CFG as well as Regular Grammars to NFA."),
      lecture(6, "Pumping Lemma for Regular Languages", "This lecture covers examples of the Pumping Lemma for Regular Languages."),
      lecture(7, "Context-Free Grammars", "This lecture covers examples from Context-Free Grammars."),
      lecture(8, "Derivation Trees, Simplification and Chomsky Normal Form", "This lecture covers examples from Parse Trees (Leftmost and Rightmost), Simplification of CFGs, and Chomsky Normal Form."),
      lecture(9, "Ambiguous Grammars", "This lecture covers examples from Ambiguous Grammars and their disambiguation."),
      lecture(10, "Pushdown Automata", "This lecture covers examples from Pushdown Automata design."),
      lecture(11, "From CFGs to PDAs", "This lecture covers examples from conversions of CFGs to PDAs."),
      lecture(12, "Pumping Lemma for Context-Free Languages", "This lecture covers examples of the Pumping Lemma for Context-Free Languages."),
      lecture(13, "Turing Machines", "This lecture covers examples from Turing Machines."),
    ],
  },
  {
    slug: "comp5361",
    code: "COMP-5361",
    name: "COMP-5361: Discrete Structures and Formal Languages",
    university: "Concordia University",
    term: "Winter 2019",
    hasProgrammingAssignments: true,
    lectures: [
      lecture(1, "Introduction to Python", "This lecture covers the basics of the Python programming language. Note that you are required to submit your programming assignments as an IPython notebook by using Google Colab."),
      lecture(2, "Propositional Equivalences, Predicates and Quantifiers", "This lecture covers Propositional Equivalences, Predicates, and Quantifiers."),
      lecture(3, "Nested Quantifiers and Rules of Inference", "This lecture covers Nested Quantifiers and Rules of Inference."),
      lecture(4, "Introduction to Proofs and Proof Methods", "This lecture covers an Introduction to Proofs and Proof Methods and Strategies."),
      lecture(5, "Sets and Set Operations", "This lecture covers an Introduction to Set Theory and Set Operations."),
      lecture(6, "Functions", "This lecture covers an Introduction to Functions."),
      lecture(7, "Relations, Closures and Orderings", "This lecture covers the Relations and Their Properties, Closures of Relations, Equivalence Relations, and Partial Orderings."),
      lecture(8, "Automata Theory and DFAs", "This lecture covers an introduction to Regular Languages and Deterministic Finite Automata (DFA)."),
      lecture(9, "Nondeterministic Finite Automata", "This lecture covers an introduction to Nondeterministic Finite Automata (NFA) and the equivalence of NFA and DFA."),
      lecture(10, "ε-NFAs and Regular Expressions", "This lecture covers Epsilon-NFA, Epsilon-Closure, conversion of Epsilon-NFA to DFA, Regular Expressions, Generalized NFA, and conversions between Automata and Regular Expressions."),
    ],
    assignments: [
      {
        name: "Assignment 1",
        url: siteAssets.teaching(
          "comp5361",
          "assignments/Programming_Assignment1_Comp5361.zip"
        ),
        subtitle: "Due: February 27th, 2019",
      },
      {
        name: "Assignment 2",
        url: siteAssets.teaching(
          "comp5361",
          "assignments/Programming_Assignment2_Comp5361.pdf"
        ),
        subtitle: "Due: April 1st, 2019",
      },
    ],
  },
];

export function getCourseBySlug(slug: string): Course | undefined {
  return courses.find((course) => course.slug === slug);
}

export function getLecture(course: Course, slug: string): Lecture | undefined {
  return course.lectures.find((lecture) => lecture.slug === slug);
}

export function lectureNeighbours(course: Course, lecture: Lecture) {
  const index = course.lectures.indexOf(lecture);
  return {
    previous: course.lectures[index - 1] as Lecture | undefined,
    next: course.lectures[index + 1] as Lecture | undefined,
  };
}
