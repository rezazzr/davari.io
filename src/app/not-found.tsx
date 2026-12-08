import ActionLink from "@/components/ActionLink";
import { routes } from "@/lib/routes";

export default function NotFound() {
  return (
    <div className="flex flex-col items-center justify-center py-24 text-center">
      <h1 className="text-7xl font-bold text-primary">404</h1>
      <p className="mt-4 text-xl text-text-muted">Page not found</p>
      <p className="mt-2 text-sm text-text-muted">
        The page you&apos;re looking for doesn&apos;t exist or has been moved.
      </p>
      <ActionLink
        href={routes.home}
        variant="solid"
        className="mt-8 rounded-lg px-6 py-2.5"
      >
        Back to Home
      </ActionLink>
    </div>
  );
}
