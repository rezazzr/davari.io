import { FaDownload, FaFilePdf } from "react-icons/fa";
import type { Course, CourseResource } from "@/data/courses";
import ExternalLink from "./ExternalLink";

type ResourceKind = "slides" | "assignments";

const resourceKinds = {
  slides: {
    title: "Tutorial Slides",
    icon: FaFilePdf,
    iconClassName: "text-danger",
  },
  assignments: {
    title: "Programming Assignments",
    icon: FaDownload,
    iconClassName: "text-primary",
  },
} as const;

function ResourceSection({
  kind,
  items,
}: {
  kind: ResourceKind;
  items: CourseResource[];
}) {
  const { title, icon: Icon, iconClassName } = resourceKinds[kind];

  return (
    <section className="mt-8">
      <h2 className="text-lg font-semibold">{title}</h2>
      <div className="mt-4 space-y-3">
        {items.map((item) => (
          <ExternalLink
            key={item.name}
            href={item.url}
            className="flex items-start gap-3 rounded-lg border border-black/5 bg-surface p-4 transition-shadow hover:shadow-md dark:border-white/5"
          >
            <Icon className={`mt-0.5 shrink-0 ${iconClassName}`} size={18} />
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
      <ResourceSection kind="slides" items={course.slides} />
      {course.assignments && (
        <ResourceSection kind="assignments" items={course.assignments} />
      )}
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
          not familiar with LaTeX, this is a good opportunity for you to caught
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
                <strong>An ipython notebook:</strong> This file should contain
                all your code and explanations. Be sure that you are using
                Python 3 not Python 2. Assignments done in Python 2 will not
                be graded. You can find an example of how your ipython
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
                  here (Github)
                </ExternalLink>
                .
              </li>
              <li>
                <strong>A PDF file:</strong> This file is the PDF of the
                ipython notebook. It is very easy to create the PDF version.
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
