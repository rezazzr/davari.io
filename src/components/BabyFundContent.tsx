import Image from "next/image";
import { babyFund } from "@/data/baby-fund";
import { siteConfig } from "@/data/site-config";
import CopyButton from "./CopyButton";
import GalleryImage from "./GalleryImage";
import RevealList from "./RevealList";
import RevealOnScroll from "./RevealOnScroll";
import SurfaceCard from "./SurfaceCard";

function Paragraphs({
  items,
  className,
}: {
  items: readonly string[];
  className?: string;
}) {
  return (
    <div className={className}>
      {items.map((paragraph) => (
        <p key={paragraph}>{paragraph}</p>
      ))}
    </div>
  );
}

function SectionIntro({
  title,
  children,
}: {
  title: string;
  children: string;
}) {
  return (
    <RevealOnScroll>
      <h2 className="text-xl font-bold text-heading">{title}</h2>
      <p className="mt-1 text-sm leading-relaxed text-text-muted">
        {children}
      </p>
    </RevealOnScroll>
  );
}

function BabyGallery() {
  const { gallery } = babyFund;
  return (
    <section>
      <SectionIntro title={gallery.title}>{gallery.intro}</SectionIntro>
      <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <RevealList>
          {gallery.photos.map((photo) => (
            <figure key={photo.src ?? photo.alt}>
              <div className="relative aspect-4/3 overflow-hidden rounded-xl border border-black/5 dark:border-white/5">
                {photo.src ? (
                  <GalleryImage
                    src={photo.src}
                    alt={photo.alt}
                    blurDataURL={photo.blurDataURL}
                  />
                ) : (
                  <div className="flex h-full w-full flex-col items-center justify-center gap-2 bg-linear-to-br from-primary/10 via-secondary/10 to-transparent text-center">
                    <span className="text-3xl" aria-hidden>
                      🖤
                    </span>
                    <span className="px-3 text-xs text-text-muted">
                      Sonogram coming soon
                    </span>
                  </div>
                )}
              </div>
              {photo.caption && (
                <figcaption className="mt-2 text-center text-sm text-text-muted">
                  {photo.caption}
                </figcaption>
              )}
            </figure>
          ))}
        </RevealList>
      </div>
    </section>
  );
}

function BabyPayments() {
  const {
    paymentIntro,
    paymentMethods,
    paymentsArePlaceholder,
    placeholderNotice,
  } = babyFund;

  return (
    <section>
      <SectionIntro title="Ways to chip in">{paymentIntro}</SectionIntro>
      {paymentsArePlaceholder && (
        <RevealOnScroll>
          <p className="mt-4 rounded-lg border border-warning/30 bg-warning/10 px-4 py-3 text-sm text-text">
            {placeholderNotice}
          </p>
        </RevealOnScroll>
      )}
      <div className="mt-4 grid grid-cols-1 gap-4">
        <RevealList>
          {paymentMethods.map((method) => (
            <SurfaceCard
              key={method.label}
              interactive={false}
              className="h-full p-6"
            >
              <div className="flex items-center gap-3">
                <Image
                  src={method.flagSrc}
                  alt={method.flagAlt}
                  width={89}
                  height={84}
                  className="h-7 w-auto shrink-0"
                />
                <div>
                  <h3 className="font-semibold">{method.label}</h3>
                  <p className="text-xs text-text-muted">{method.region}</p>
                </div>
              </div>
              <div className="mt-4 flex items-center justify-between gap-3 rounded-lg bg-black/5 px-3 py-2 dark:bg-white/5">
                <code className="truncate text-sm">{method.email}</code>
                <CopyButton
                  value={method.email}
                  label={`${method.label} email`}
                />
              </div>
              {method.note && (
                <p className="mt-3 text-xs leading-relaxed text-text-muted">
                  {method.note}
                </p>
              )}
            </SurfaceCard>
          ))}
        </RevealList>
      </div>
    </section>
  );
}

function BabyWaysToHelp() {
  const { waysToHelp } = babyFund;
  return (
    <section>
      <SectionIntro title={waysToHelp.title}>{waysToHelp.intro}</SectionIntro>
      <div className="mt-5 space-y-3">
        {waysToHelp.items.map((item, index) => (
          <RevealOnScroll key={item.text} index={index}>
            <div className="flex gap-3">
              <span className="text-xl" aria-hidden>
                {item.emoji}
              </span>
              <span className="text-sm leading-relaxed text-text-muted">
                {item.text}
              </span>
            </div>
          </RevealOnScroll>
        ))}
      </div>
    </section>
  );
}

export default function BabyFundContent() {
  const { hero, whyFund, giftsNote, thankYou } = babyFund;

  return (
    <div className="space-y-12">
      <div className="flex flex-col gap-10 lg:flex-row lg:items-start lg:gap-12">
        <div className="space-y-10 lg:w-7/12">
          <RevealOnScroll>
            <div className="rounded-3xl bg-linear-to-br from-primary/10 via-secondary/10 to-transparent p-8 sm:p-10">
              <p className="text-sm font-semibold uppercase tracking-wide text-primary">
                {hero.eyebrow}
              </p>
              <h1 className="mt-2 text-3xl font-bold text-heading sm:text-4xl">
                {hero.title}
              </h1>
              <Paragraphs
                items={hero.paragraphs}
                className="mt-4 space-y-3 leading-relaxed text-text-muted"
              />
            </div>
          </RevealOnScroll>
          <BabyGallery />
          <section>
            <RevealOnScroll>
              <SurfaceCard interactive={false} className="p-6">
                <h2 className="text-xl font-bold text-heading">
                  {whyFund.title}
                </h2>
                <Paragraphs
                  items={whyFund.paragraphs}
                  className="mt-3 space-y-3 text-sm leading-relaxed text-text-muted"
                />
              </SurfaceCard>
            </RevealOnScroll>
          </section>
        </div>

        <div className="space-y-10 lg:w-5/12">
          <BabyPayments />
          <BabyWaysToHelp />
          <RevealOnScroll>
            <div className="rounded-xl border border-black/5 bg-secondary/5 p-6 dark:border-white/5">
              <h2 className="text-lg font-bold text-heading">
                {giftsNote.title}
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-text-muted">
                {giftsNote.body}
              </p>
            </div>
          </RevealOnScroll>
        </div>
      </div>

      <RevealOnScroll>
        <div className="rounded-2xl border border-black/5 bg-linear-to-br from-primary/10 to-secondary/10 p-8 text-center dark:border-white/5">
          <h2 className="text-xl font-bold text-heading">{thankYou.title}</h2>
          <p className="mx-auto mt-3 max-w-2xl leading-relaxed text-text-muted">
            {thankYou.body}
          </p>
          <a
            href={`mailto:${siteConfig.email}`}
            className="mt-5 inline-flex items-center gap-2 rounded-lg bg-primary/10 px-5 py-2.5 text-sm font-semibold text-primary transition-all hover:bg-primary/20 active:scale-95"
          >
            {thankYou.ctaLabel}
          </a>
        </div>
      </RevealOnScroll>
    </div>
  );
}
