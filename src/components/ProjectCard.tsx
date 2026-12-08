import { FaGithub, FaFileAlt } from "react-icons/fa";
import type { Project } from "@/data/projects";
import { routes, siteAssets } from "@/lib/routes";
import ActionLink from "./ActionLink";
import MediaVisual from "./MediaVisual";
import SurfaceCard from "./SurfaceCard";

interface ProjectCardProps {
  project: Project;
  priority?: boolean;
}

export default function ProjectCard({ project, priority = false }: ProjectCardProps) {
  return (
    <SurfaceCard className="@container flow-root p-6 wrap-anywhere">
      <div className="flex flex-col gap-3 @xs:flex-row @xs:items-center @xs:gap-4 @xl:contents">
        <MediaVisual
          src={siteAssets.image(project.visual)}
          alt={project.name}
          width={200}
          height={200}
          priority={priority}
          className={`shrink-0 self-center @xs:w-1/3 @xs:max-w-32 @xl:float-start @xl:me-5 @xl:mb-3 @xl:max-w-48 ${project.round ? "rounded-full" : "rounded-lg"}`}
          style={{ objectFit: "contain" }}
        />
        <h3 className="text-lg font-semibold">{project.name}</h3>
      </div>

      <div
        className="mt-2 text-sm leading-relaxed text-text-muted [&_a]:text-primary [&_a]:underline [&_li]:ml-4 [&_li]:list-decimal [&_ol]:mt-1 [&_ol]:flow-root"
        dangerouslySetInnerHTML={{ __html: project.descr }}
      />

      <div className="mt-4 flex flex-wrap gap-3">
        {project.github && (
          <ActionLink
            href={project.github}
            variant="secondary"
          >
            <FaGithub size={14} />
            GitHub
          </ActionLink>
        )}
        <ActionLink href={routes.project(project.reportSlug)}>
          <FaFileAlt size={14} />
          Report
        </ActionLink>
      </div>
    </SurfaceCard>
  );
}
