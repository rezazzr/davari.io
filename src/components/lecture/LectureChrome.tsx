import Link from "next/link";
import { FaArrowLeft, FaArrowRight } from "react-icons/fa";
import type { Course, Lecture } from "@/data/courses";
import { cx } from "@/lib/class-names";
import type { LectureContent } from "@/lib/lectures";
import { routes } from "@/lib/routes";
import { controlBase, controlVariants } from "../control-styles";
import RevealAllButton from "./RevealAllButton";

interface LectureProps {
  course: Course;
  lecture: Lecture;
}

interface NeighbourProps {
  previous?: Lecture;
  next?: Lecture;
}

export function LectureEyebrow({ course, lecture, previous, next }: LectureProps & NeighbourProps) {
  return (
    <div className="mb-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-sm text-text-muted">
      <nav aria-label="Breadcrumb">
        <ol className="flex flex-wrap items-center gap-1.5">
          <li>
            <Link className="hover:text-primary hover:underline" href={routes.teaching}>Teaching</Link>
          </li>
          <li aria-hidden="true">/</li>
          <li>
            <Link className="hover:text-primary hover:underline" href={routes.course(course.slug)}>{course.code}</Link>
          </li>
          <li aria-hidden="true">/</li>
          <li aria-current="page">Lecture {lecture.number}</li>
        </ol>
      </nav>
      <nav aria-label="Previous and next lecture" className="flex items-center gap-1">
        {previous && (
          <Link
            rel="prev"
            href={routes.lecture(course.slug, previous.slug)}
            className={cx(controlBase, controlVariants.subtle)}
            title={`Lecture ${previous.number}: ${previous.title}`}
          >
            <FaArrowLeft aria-hidden /> Lecture {previous.number}
          </Link>
        )}
        {next && (
          <Link
            rel="next"
            href={routes.lecture(course.slug, next.slug)}
            className={cx(controlBase, controlVariants.subtle)}
            title={`Lecture ${next.number}: ${next.title}`}
          >
            Lecture {next.number} <FaArrowRight aria-hidden />
          </Link>
        )}
      </nav>
      <p className="w-full text-xs font-semibold uppercase tracking-wider text-primary">
        Lecture {lecture.number} of {course.lectures.length} · {course.term}
      </p>
    </div>
  );
}

function plural(count: number, word: string) {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

export function LectureActions({ content }: { content: LectureContent }) {
  const { problems, solutions } = content;
  const summary = [
    problems > 0 && plural(problems, "problem"),
    solutions > 0 ? "worked solutions included" : problems > 0 && "no solutions in the original slides",
  ].filter(Boolean).join(" · ");
  if (!content.revealable && !summary) return null;
  return (
    <div className="mt-4 flex flex-wrap items-center gap-2">
      {content.revealable && <RevealAllButton />}
      {summary && <span className="text-sm text-text-muted">{summary}</span>}
    </div>
  );
}

function PagerCard({ href, rel, direction, label, title }: {
  href: string;
  rel?: string;
  direction: "previous" | "next";
  label: string;
  title: string;
}) {
  const next = direction === "next";
  return (
    <Link
      href={href}
      rel={rel}
      className={cx(
        "group flex flex-col gap-1 rounded-xl border border-black/5 bg-surface p-4 shadow-sm transition-all",
        "hover:-translate-y-0.5 hover:border-primary/35 hover:shadow-md dark:border-white/5",
        next && "text-right sm:col-start-2"
      )}
    >
      <span className={cx("flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-primary", next && "justify-end")}>
        {!next && <FaArrowLeft aria-hidden />} {label} {next && <FaArrowRight aria-hidden />}
      </span>
      <span className="font-medium text-text">{title}</span>
    </Link>
  );
}

export function LecturePager({ course, previous, next }: { course: Course } & NeighbourProps) {
  const overview = routes.course(course.slug);
  return (
    <nav aria-label="Lecture navigation" className="mt-12 border-t border-black/10 pt-8 dark:border-white/10">
      <div className="grid gap-3 sm:grid-cols-2">
        {previous ? (
          <PagerCard href={routes.lecture(course.slug, previous.slug)} rel="prev" direction="previous"
            label={`Lecture ${previous.number}`} title={previous.title} />
        ) : (
          <PagerCard href={overview} direction="previous" label="Course overview" title={course.name} />
        )}
        {next ? (
          <PagerCard href={routes.lecture(course.slug, next.slug)} rel="next" direction="next"
            label={`Lecture ${next.number}`} title={next.title} />
        ) : (
          <PagerCard href={overview} direction="next" label="Course overview" title={course.name} />
        )}
      </div>
      <p className="mt-6 text-center text-sm">
        <Link className="text-primary hover:underline" href={overview}>
          All {course.code} lectures
        </Link>
      </p>
    </nav>
  );
}
