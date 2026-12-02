// Links and wording the page uses to present the heliaAI platform. Wording follows the HELIA AI Developer Hub's
// brand language: "heliaAI platform" in running text, "HELIA AI Developer Hub" for the site.
export const HUB_URL = 'https://ambiqai.github.io/helia-developer-hub/';
export const AMBIQ_URL = 'https://ambiq.com/';
export const SOURCE_URL = 'https://github.com/AmbiqAI/face-blur';

export interface PlatformProduct {
  name: string;
  /** What this demo uses it for, when it does. */
  usedFor?: string;
  /** Absent when the product has no public page yet. */
  href?: string;
}

export const PLATFORM_PRODUCTS: readonly PlatformProduct[] = [
  { name: 'heliaEDGE', href: 'https://github.com/AmbiqAI/helia-edge' },
  { name: 'heliaCORE', href: 'https://ambiq.com/ai/heliacore/' },
  { name: 'heliaRT', href: 'https://ambiq.com/ai/heliart/' },
  {
    name: 'heliaAOT',
    usedFor: 'compiles the face model to C',
    href: 'https://ambiq.com/ai/heliaaot/',
  },
  { name: 'heliaPROFILER', href: 'https://ambiq.com/ai/heliaprofiler/' },
];

export const FOOTER_LINKS: readonly { label: string; href: string }[] = [
  { label: 'HELIA AI Developer Hub', href: HUB_URL },
  { label: 'heliaAOT', href: 'https://ambiq.com/ai/heliaaot/' },
  { label: 'Source', href: SOURCE_URL },
];
