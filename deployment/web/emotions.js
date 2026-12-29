// Order is shared by the lettering, the river and the shader. `speed` and
// `turbulence` give each emotion its own way of moving.
export const EMOTIONS = [
  { name: "joy", hex: "#ffb700", speed: 1.0, turbulence: 0.7 },
  { name: "surprise", hex: "#ff4db2", speed: 1.7, turbulence: 1.0 },
  { name: "neutral", hex: "#8fa3b8", speed: 0.4, turbulence: 0.35 },
  { name: "sadness", hex: "#1f78ff", speed: 0.3, turbulence: 0.45 },
  { name: "fear", hex: "#8c40ff", speed: 1.5, turbulence: 1.35 },
  { name: "anger", hex: "#ff2a26", speed: 2.3, turbulence: 1.7 },
  { name: "disgust", hex: "#93dc00", speed: 0.8, turbulence: 1.4 },
];
export const hexOf = Object.fromEntries(EMOTIONS.map((e) => [e.name, e.hex]));
