import { FaGithub, FaFileAlt } from "react-icons/fa";
import Link from "next/link";
import type { Project } from "@/data/projects";
import MediaVisual from "./MediaVisual";
import SurfaceCard from "./SurfaceCard";

interface ProjectCardProps {
  project: Project;
  priority?: boolean;
}

export default function ProjectCard({ project, priority = false }: ProjectCardProps) {
  return (
    <SurfaceCard className="@container p-6">
      <div className="flex flex-col gap-6 @xl:flex-row">
        <div className="shrink-0 @xl:w-48">
          <MediaVisual
            src={`/assets/img/${project.visual}`}
            alt={project.name}
            width={200}
            height={200}
            priority={priority}
            className={project.round ? "rounded-full" : "rounded-lg"}
            style={{ objectFit: "contain" }}
          />
        </div>

        <div className="min-w-0 flex-1 wrap-anywhere">
          <h3 className="text-lg font-semibold">{project.name}</h3>
          <div
            className="mt-2 text-sm leading-relaxed text-text-muted [&_a]:text-primary [&_a]:underline [&_li]:ml-4 [&_li]:list-decimal [&_ol]:mt-1"
            dangerouslySetInnerHTML={{ __html: project.descr }}
          />

          <div className="mt-4 flex flex-wrap gap-3">
            {project.github && (
              <a
                href={project.github}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded-md bg-black/5 dark:bg-white/5 px-3 py-1.5 text-sm font-medium transition-all hover:bg-black/10 dark:hover:bg-white/10 active:scale-95"
              >
                <FaGithub size={14} />
                GitHub
              </a>
            )}
            <Link
              href={`/projects/${project.reportSlug}`}
              className="inline-flex items-center gap-1 rounded-md bg-primary/10 px-3 py-1.5 text-sm font-medium text-primary transition-all hover:bg-primary/20 active:scale-95"
            >
              <FaFileAlt size={14} />
              Report
            </Link>
          </div>
        </div>
      </div>
    </SurfaceCard>
  );
}
