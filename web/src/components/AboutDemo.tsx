import { AccordionContent, AccordionItem, AccordionTrigger } from '@ambiqai/helia-ui/react/accordion';

import { DEMO_INFO, LICENCE_NOTE } from '../demo-info';

interface AboutDemoProps {
  offeredVersion: string | null;
  boardVersion: string | null;
}

export function AboutDemo({ offeredVersion, boardVersion }: AboutDemoProps) {
  const rows: [string, string][] = [
    ['Model', DEMO_INFO.model],
    ['Input', DEMO_INFO.input],
    ['Compute', DEMO_INFO.macs],
    ['Weights', DEMO_INFO.weights],
    ['Scratch memory', DEMO_INFO.scratch],
    ['Firmware image', DEMO_INFO.image],
    [
      'Accuracy',
      `${DEMO_INFO.halfFace} of faces at least half blurred, ${DEMO_INFO.wholeFace} wholly blurred (${DEMO_INFO.accuracySet})`,
    ],
    ['Firmware offered here', offeredVersion ?? '–'],
    ['Firmware on the board', boardVersion ?? '–'],
  ];
  return (
    <AccordionItem value="about" data-testid="about-item">
      <AccordionTrigger>About this demo</AccordionTrigger>
      <AccordionContent>
        <dl className="grid gap-2">
          {rows.map(([label, value]) => (
            <div key={label}>
              <dt className="text-caption text-ink-muted">{label}</dt>
              <dd className="text-label text-ink">{value}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-3 text-caption text-ink-muted">{LICENCE_NOTE}</p>
      </AccordionContent>
    </AccordionItem>
  );
}
