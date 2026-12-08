"use client";

import { useEffect, useRef } from "react";
import { useTheme } from "@/hooks/useTheme";
import { ParticleNetwork as ParticleNetworkEngine } from "@/lib/particle-network";
import { siteAssets } from "@/lib/routes";

interface ParticleNetworkProps {
  imageSrc?: string;
}

export default function ParticleNetwork({
  imageSrc = siteAssets.portrait,
}: ParticleNetworkProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const networkRef = useRef<ParticleNetworkEngine | null>(null);
  const { isDark } = useTheme();
  const darkRef = useRef(isDark);
  darkRef.current = isDark;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const network = new ParticleNetworkEngine(canvas, imageSrc, darkRef.current);
    network.start();
    networkRef.current = network;
    return () => {
      network.destroy();
      networkRef.current = null;
    };
  }, [imageSrc]);

  useEffect(() => {
    networkRef.current?.setDark(isDark);
  }, [isDark]);

  return (
    <canvas
      ref={canvasRef}
      className="pointer-events-none absolute inset-0 z-10"
      aria-hidden="true"
    />
  );
}
