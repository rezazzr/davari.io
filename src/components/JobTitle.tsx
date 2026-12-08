import { siteConfig } from "@/data/site-config";
import ExternalLink from "./ExternalLink";

interface JobTitleProps {
  short?: boolean;
}

export default function JobTitle({ short = false }: JobTitleProps) {
  const { employer } = siteConfig.owner;

  return (
    <>
      <span className="text-secondary dark:text-[#b8a3e0]">
        {short ? siteConfig.owner.shortRole : siteConfig.owner.role} @
      </span>{" "}
      <ExternalLink
        href={employer.url}
        className="font-medium text-primary dark:text-[#7fd47d]"
      >
        {employer.name}
      </ExternalLink>
    </>
  );
}
