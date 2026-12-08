import Link from "next/link";
import { FaArrowRight, FaDownload } from "react-icons/fa";
import type { Course, CourseResource } from "@/data/courses";
import { routes } from "@/lib/routes";
import ExternalLink from "./ExternalLink";

function LectureList({ course }: { course: Course }) {
  return (
    <section className="mt-8">
      <h2 className="text-lg font-semibold">Lectures</h2>
      <p className="mt-1 text-sm text-text-muted">
        Each lecture opens as a page with its problems, step-by-step solutions and figures.
      </p>
      <ol className="mt-4 space-y-3">
        {course.lectures.map((lecture) => (
          <li key={lecture.slug}>
            <Link
              href={routes.lecture(course.slug, lecture.slug)}
              className="group flex items-start gap-3 rounded-lg border border-black/5 bg-surface p-4 transition-all hover:border-primary/35 hover:shadow-md dark:border-white/5"
            >
              <span
                aria-hidden="true"
                className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/10 text-sm font-semibold text-primary"
              >
                {lecture.number}
              </span>
              <span className="min-w-0">
                <span className="block font-medium">
                  <span className="sr-only">Lecture {lecture.number}: </span>
                  {lecture.title}
                  <FaArrowRight
                    aria-hidden
                    className="ml-1.5 inline-block text-xs text-primary opacity-0 transition-opacity group-hover:opacity-100"
                  />
                </span>
                <span className="mt-0.5 block text-sm text-text-muted">{lecture.summary}</span>
              </span>
            </Link>
          </li>
        ))}
      </ol>
    </section>
  );
}

function AssignmentList({ items }: { items: CourseResource[] }) {
  return (
    <section className="mt-8">
      <h2 className="text-lg font-semibold">Programming Assignments</h2>
      <div className="mt-4 space-y-3">
        {items.map((item) => (
          <ExternalLink
            key={item.name}
            href={item.url}
            className="flex items-start gap-3 rounded-lg border border-black/5 bg-surface p-4 transition-shadow hover:shadow-md dark:border-white/5"
          >
            <FaDownload className="mt-0.5 shrink-0 text-primary" size={18} />
            <div>
              <h3 className="font-medium">{item.name}</h3>
              <p className="text-sm text-text-muted">{item.subtitle}</p>
            </div>
          </ExternalLink>
        ))}
      </div>
    </section>
  );
}

export function CourseResources({ course }: { course: Course }) {
  return (
    <>
      <LectureList course={course} />
      {course.assignments && <AssignmentList items={course.assignments} />}
    </>
  );
}

export function SubmissionInstructions({
  hasProgrammingAssignments = false,
}: {
  hasProgrammingAssignments?: boolean;
}) {
  return (
    <section className="mt-8 rounded-xl border border-black/5 bg-surface p-6 dark:border-white/5">
      <h2 className="text-lg font-semibold">
        Assignment Submission Instructions
      </h2>
      <div className="mt-3 space-y-3 text-sm leading-relaxed text-text-muted">
        <p>
          <strong>Theory assignments:</strong> You are expected to submit your
          solutions as PDF. Other formats will not be graded. There will be a
          grade associated with how neat, readable, and organized your
          assignment is, hence I recommend against submitting a handwritten
          solution. I suggest using LaTeX and submitting the PDF. If you are
          not familiar with LaTeX, this is a good opportunity for you to catch
          up with it, since sooner or later you will have to use it. Here is a
          good{" "}
          <ExternalLink
            href="https://www.overleaf.com/learn/latex/Tutorials"
            className="text-primary underline"
          >
            tutorial
          </ExternalLink>{" "}
          for it. The other option would be using Microsoft Word, and
          submitting the PDF.
        </p>

        {hasProgrammingAssignments && (
          <>
            <p>
              <strong>Programming assignments:</strong> You are expected to
              submit the following, using{" "}
              <ExternalLink
                href="https://colab.research.google.com/"
                className="text-primary underline"
              >
                Google Colab
              </ExternalLink>
              :
            </p>
            <ol className="ml-6 list-decimal space-y-1">
              <li>
                <strong>An IPython notebook:</strong> This file should contain
                all your code and explanations. Be sure that you are using
                Python 3, not Python 2. Assignments done in Python 2 will not
                be graded. You can find an example of what your IPython
                notebook should look like{" "}
                <ExternalLink
                  href="https://drive.google.com/file/d/1Y3Jwl-v7_l7Kfpq48KWKBJeKKwJaDV36/view?usp=sharing"
                  className="text-primary underline"
                >
                  here (Colab)
                </ExternalLink>{" "}
                and{" "}
                <ExternalLink
                  href="https://github.com/rezazzr/GVF_SR_reinforcement_learning/blob/master/GVF_SR.ipynb"
                  className="text-primary underline"
                >
                  here (GitHub)
                </ExternalLink>
                .
              </li>
              <li>
                <strong>A PDF file:</strong> This file is the PDF of the
                IPython notebook. It is very easy to create the PDF version.
                Search it online and if you could not find any solutions, you
                can ask me during the tutorials.
              </li>
            </ol>
          </>
        )}
      </div>
    </section>
  );
}
