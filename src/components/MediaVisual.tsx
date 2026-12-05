"use client";

import { useEffect, useRef, useState } from "react";
import Image from "next/image";

interface MediaVisualProps {
  src: string;
  alt: string;
  width: number;
  height: number;
  priority?: boolean;
  className?: string;
  style?: React.CSSProperties;
}

function LazyVideo({
  src,
  alt,
  width,
  height,
  priority = false,
  className = "",
  style,
}: MediaVisualProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [shouldLoad, setShouldLoad] = useState(priority);
  const poster = src.replace(/\.mp4$/, "-poster.webp");

  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;

    const prefersReducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setShouldLoad(true);
          if (!prefersReducedMotion) {
            el.play().catch(() => {});
          }
        } else {
          el.pause();
        }
      },
      { rootMargin: "200px 0px" }
    );

    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const el = videoRef.current;
    if (!el || !shouldLoad) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    el.load();
    el.play().catch(() => {});
  }, [shouldLoad]);

  return (
    <video
      ref={videoRef}
      width={width}
      height={height}
      poster={poster}
      autoPlay={priority}
      loop
      muted
      playsInline
      preload={priority ? "auto" : "none"}
      aria-label={alt}
      className={className}
      style={style}
    >
      {shouldLoad && <source src={src} type="video/mp4" />}
    </video>
  );
}

export default function MediaVisual(props: MediaVisualProps) {
  if (props.src.endsWith(".mp4")) {
    return <LazyVideo {...props} />;
  }

  return (
    <Image
      src={props.src}
      alt={props.alt}
      width={props.width}
      height={props.height}
      loading={props.priority ? "eager" : "lazy"}
      priority={props.priority}
      className={props.className}
      style={props.style}
    />
  );
}
