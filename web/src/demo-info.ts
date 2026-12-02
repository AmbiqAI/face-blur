// Figures the page quotes about this demo. Every value is stated in README.md, docs/api.md or docs/performance.md
// (250 MHz, JPEG-domain model, default blur threshold 0.20); keep them in step when those change.
export const DEMO_INFO = {
  model: 'face_blur_dct (JPEG-domain)',
  input: '320 x 240 JPEG, read as a 40 x 30 grid of 8 x 8 blocks',
  macs: '36.2 M multiply-accumulates, 25 layers',
  weights: '198,276 bytes (INT8)',
  scratch: '80 KB DTCM + 240 KB SRAM, no heap',
  image: '351,628 bytes',
  inferenceMs: 73.0,
  fps: 12.5,
  captureToHostMs: 113.5,
  halfFace: '93.1 %',
  wholeFace: '72.3 %',
  accuracySet: 'WIDER FACE validation images scaled to 320 x 240',
} as const;

export const LICENCE_NOTE =
  'The face model was trained on masks from a CelebAMask-HQ model, whose licence is for non-commercial research only; ' +
  'the model inherits that restriction. A face the model misses is not blurred.';
