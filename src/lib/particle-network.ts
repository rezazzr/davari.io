interface RGB {
  r: number;
  g: number;
  b: number;
}

interface Particle {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  color: RGB;
  cellX: number;
  cellY: number;
}

const CONNECTION_DISTANCE = 130;
const PARTICLE_COUNT = 24;
const SAMPLE_SIZE = 64;
const INNER_RATIO = 0.35;
const OUTER_RATIO = 0.3;
const DEFAULT_COLOR = { r: 120, g: 120, b: 120 };

export class ParticleNetwork {
  private readonly canvas: HTMLCanvasElement;
  private readonly context: CanvasRenderingContext2D;
  private readonly imageSrc: string;
  private readonly grid = new Map<number, Particle[]>();
  private readonly prefersReducedMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)"
  ).matches;
  private readonly resizeObserver: ResizeObserver;
  private readonly intersectionObserver: IntersectionObserver;
  private particles: Particle[] = [];
  private imageData: ImageData | null = null;
  private frame = 0;
  private gridColumns = 0;
  private gridRows = 0;
  private ringInner = 0;
  private ringOuter = 0;
  private centerX = 0;
  private centerY = 0;
  private initialized = false;
  private inView = true;
  private destroyed = false;
  private dark: boolean;

  constructor(
    canvas: HTMLCanvasElement,
    imageSrc: string,
    dark: boolean
  ) {
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Canvas rendering is unavailable");

    this.canvas = canvas;
    this.context = context;
    this.imageSrc = imageSrc;
    this.dark = dark;
    this.resizeObserver = new ResizeObserver(this.handleResize);
    this.intersectionObserver = new IntersectionObserver(
      ([entry]) => {
        this.inView = entry.isIntersecting;
        this.startOrPause();
      },
      { threshold: 0 }
    );
  }

  start() {
    this.resize();
    this.loadImage();

    const parent = this.canvas.parentElement;
    if (parent) this.resizeObserver.observe(parent);
    this.intersectionObserver.observe(this.canvas);
    document.addEventListener("visibilitychange", this.startOrPause);
  }

  setDark(dark: boolean) {
    if (this.dark === dark) return;
    this.dark = dark;
    if (this.initialized && this.prefersReducedMotion) this.draw(false);
  }

  destroy() {
    this.destroyed = true;
    this.stop();
    this.resizeObserver.disconnect();
    this.intersectionObserver.disconnect();
    document.removeEventListener("visibilitychange", this.startOrPause);
  }

  private loadImage() {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.onload = () => {
      if (this.destroyed) return;
      const sample = document.createElement("canvas");
      sample.width = SAMPLE_SIZE;
      sample.height = SAMPLE_SIZE;
      const context = sample.getContext("2d");
      if (context) {
        context.drawImage(image, 0, 0, SAMPLE_SIZE, SAMPLE_SIZE);
        this.imageData = context.getImageData(0, 0, SAMPLE_SIZE, SAMPLE_SIZE);
      }
      this.initialize();
    };
    image.onerror = (event) => {
      if (this.destroyed) return;
      console.warn(`Unable to sample ${this.imageSrc}`, event);
      this.initialize();
    };
    image.src = this.imageSrc;
  }

  private initialize() {
    this.createParticles();
    this.initialized = true;
    this.startOrPause();
  }

  private readonly handleResize = () => {
    this.resize();
    if (!this.initialized) return;
    this.createParticles();
    if (this.prefersReducedMotion) this.draw(false);
  };

  private resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;

    this.canvas.width = parent.clientWidth;
    this.canvas.height = parent.clientHeight;
    this.gridColumns = Math.ceil(this.canvas.width / CONNECTION_DISTANCE) + 1;
    this.gridRows = Math.ceil(this.canvas.height / CONNECTION_DISTANCE) + 1;
  }

  private createParticles() {
    this.updateRing();
    const scale = this.canvas.height / SAMPLE_SIZE;
    const imageOffsetX = (this.canvas.width - SAMPLE_SIZE * scale) / 2;

    this.particles = Array.from({ length: PARTICLE_COUNT }, (_, id) => {
      const angle = Math.random() * Math.PI * 2;
      const radius =
        this.ringInner + Math.random() * (this.ringOuter - this.ringInner);
      const x = this.centerX + Math.cos(angle) * radius;
      const y = this.centerY + Math.sin(angle) * radius;

      return {
        id,
        x,
        y,
        vx: (Math.random() - 0.5) * 0.4,
        vy: (Math.random() - 0.5) * 0.4,
        color: this.samplePixel((x - imageOffsetX) / scale, y / scale),
        cellX: 0,
        cellY: 0,
      };
    });
  }

  private updateRing() {
    this.centerX = this.canvas.width / 2;
    this.centerY = this.canvas.height / 2;
    const halfSize = Math.min(this.canvas.width, this.canvas.height) / 2;
    this.ringInner = halfSize * (1 - INNER_RATIO);
    this.ringOuter = halfSize * (1 + OUTER_RATIO);
  }

  private samplePixel(imageX: number, imageY: number): RGB {
    if (!this.imageData) return DEFAULT_COLOR;

    const x = Math.max(0, Math.min(Math.floor(imageX), SAMPLE_SIZE - 1));
    const y = Math.max(0, Math.min(Math.floor(imageY), SAMPLE_SIZE - 1));
    const index = (y * SAMPLE_SIZE + x) * 4;
    return {
      r: this.imageData.data[index],
      g: this.imageData.data[index + 1],
      b: this.imageData.data[index + 2],
    };
  }

  private updateGrid() {
    this.grid.clear();
    for (const particle of this.particles) {
      particle.cellX = Math.floor(particle.x / CONNECTION_DISTANCE);
      particle.cellY = Math.floor(particle.y / CONNECTION_DISTANCE);
      const key = particle.cellY * this.gridColumns + particle.cellX;
      const cell = this.grid.get(key);
      if (cell) cell.push(particle);
      else this.grid.set(key, [particle]);
    }
  }

  private moveParticles() {
    for (const particle of this.particles) {
      particle.x += particle.vx;
      particle.y += particle.vy;
      const dx = particle.x - this.centerX;
      const dy = particle.y - this.centerY;
      const distance = Math.hypot(dx, dy);
      if (distance >= this.ringInner && distance <= this.ringOuter) continue;
      if (distance === 0) continue;

      const normalX = dx / distance;
      const normalY = dy / distance;
      const dot =
        particle.vx * normalX + particle.vy * normalY;
      particle.vx -= 2 * dot * normalX;
      particle.vy -= 2 * dot * normalY;
      const clamped = Math.max(
        this.ringInner,
        Math.min(distance, this.ringOuter)
      );
      particle.x = this.centerX + normalX * clamped;
      particle.y = this.centerY + normalY * clamped;
    }
  }

  private adjustedColor(color: RGB) {
    return this.dark
      ? color
      : { r: 255 - color.r, g: 255 - color.g, b: 255 - color.b };
  }

  private drawConnections() {
    const distanceLimit = CONNECTION_DISTANCE ** 2;
    const opacity = this.dark ? 1 : 0.7;

    for (const particle of this.particles) {
      for (let offsetX = -1; offsetX <= 1; offsetX++) {
        for (let offsetY = -1; offsetY <= 1; offsetY++) {
          const x = particle.cellX + offsetX;
          const y = particle.cellY + offsetY;
          if (x < 0 || y < 0 || x >= this.gridColumns || y >= this.gridRows) {
            continue;
          }

          const neighbors = this.grid.get(y * this.gridColumns + x);
          if (!neighbors) continue;
          for (const neighbor of neighbors) {
            if (neighbor.id <= particle.id) continue;
            const distanceSquared =
              (particle.x - neighbor.x) ** 2 +
              (particle.y - neighbor.y) ** 2;
            if (distanceSquared >= distanceLimit) continue;

            const distance = Math.sqrt(distanceSquared);
            const mixed = this.adjustedColor({
              r: (particle.color.r + neighbor.color.r) >> 1,
              g: (particle.color.g + neighbor.color.g) >> 1,
              b: (particle.color.b + neighbor.color.b) >> 1,
            });
            const alpha =
              (1 - distance / CONNECTION_DISTANCE) * 0.2 * opacity;
            this.context.strokeStyle = `rgba(${mixed.r},${mixed.g},${mixed.b},${alpha})`;
            this.context.lineWidth = 1;
            this.context.beginPath();
            this.context.moveTo(particle.x, particle.y);
            this.context.lineTo(neighbor.x, neighbor.y);
            this.context.stroke();
          }
        }
      }
    }
  }

  private draw(move: boolean) {
    this.context.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (move) this.moveParticles();
    this.updateGrid();
    this.drawConnections();

    const opacity = this.dark ? 0.5 : 0.35;
    for (const particle of this.particles) {
      const color = this.adjustedColor(particle.color);
      this.context.fillStyle = `rgba(${color.r},${color.g},${color.b},${opacity})`;
      this.context.beginPath();
      this.context.arc(particle.x, particle.y, 2.5, 0, Math.PI * 2);
      this.context.fill();
    }
  }

  private readonly animate = () => {
    if (!this.inView || document.hidden) {
      this.frame = 0;
      return;
    }
    this.draw(true);
    this.frame = requestAnimationFrame(this.animate);
  };

  private readonly startOrPause = () => {
    if (!this.initialized || this.destroyed) return;
    if (this.prefersReducedMotion) {
      this.draw(false);
      return;
    }
    if (this.inView && !document.hidden) {
      if (!this.frame) this.frame = requestAnimationFrame(this.animate);
    } else {
      this.stop();
    }
  };

  private stop() {
    if (!this.frame) return;
    cancelAnimationFrame(this.frame);
    this.frame = 0;
  }
}
