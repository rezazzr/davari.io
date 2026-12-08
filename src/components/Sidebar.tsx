import Image from "next/image";
import { FaFileDownload } from "react-icons/fa";
import { siteConfig } from "@/data/site-config";
import { siteAssets } from "@/lib/routes";
import ActionLink from "./ActionLink";
import JobTitle from "./JobTitle";
import NavList from "./NavList";
import SocialLinks from "./SocialLinks";
import ThemeToggle from "./ThemeToggle";

export default function Sidebar() {
  return (
    <aside className="hidden md:flex h-full flex-col gap-6 p-6">
      <div className="flex flex-col items-center gap-3 text-center">
        <Image
          src={siteAssets.avatar}
          alt={siteConfig.owner.name}
          width={120}
          height={120}
          className="rounded-full"
          priority
        />
        <div>
          <p className="text-xl font-bold text-heading">
            {siteConfig.owner.name}
          </p>
          <p className="job-title mt-1 text-sm text-text-muted">
            <JobTitle />
          </p>
        </div>
        <p className="text-sm text-text-muted">{siteConfig.owner.bio}</p>
      </div>

      <ActionLink
        href={siteAssets.resume}
        target="_blank"
        className="flex items-center justify-center gap-2 rounded-lg bg-primary/10 px-4 py-2 text-sm font-medium text-primary transition-colors hover:bg-primary/20"
      >
        <FaFileDownload size={14} />
        Download CV
      </ActionLink>

      <NavList />

      <div className="mt-auto flex items-center justify-center gap-3">
        <SocialLinks />
        <ThemeToggle />
      </div>
    </aside>
  );
}
