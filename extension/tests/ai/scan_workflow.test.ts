import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  extractSourceDomain,
  getRiskAssessment,
  isSupportedPageUrl,
  toStoredScanOutcome,
} from '../../src/ai/scanService.ts';
import { HoaxprotektModelRunner, ScanError } from '../../src/ai/tfjsRuntime.ts';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BUNDLE_PATH = path.resolve(HERE, '../golden/synthetic_test_bundle.json');
const rawSyntheticBundle = JSON.parse(
  readFileSync(BUNDLE_PATH, 'utf8'),
) as Record<string, unknown>;

test('isSupportedPageUrl permits only http and https webpages', () => {
  assert.equal(isSupportedPageUrl('https://example.com/internship'), true);
  assert.equal(isSupportedPageUrl('http://127.0.0.1:8080/page'), true);
  assert.equal(isSupportedPageUrl('chrome://extensions'), false);
  assert.equal(isSupportedPageUrl('chrome-extension://abc/index.html'), false);
  assert.equal(isSupportedPageUrl('edge://settings'), false);
  assert.equal(isSupportedPageUrl('file:///C:/test.html'), false);
  assert.equal(isSupportedPageUrl('about:blank'), false);
  assert.equal(isSupportedPageUrl(undefined), false);
  assert.equal(isSupportedPageUrl(''), false);
});

test('HoaxprotektModelRunner rejects scans before a bundle is loaded', async () => {
  const runner = new HoaxprotektModelRunner();
  await assert.rejects(
    () => runner.scanText('Urgent internship offer!'),
    (err: unknown) => err instanceof ScanError && err.code === 'MODEL_NOT_LOADED',
  );
  runner.dispose();
});

test('HoaxprotektModelRunner rejects invalid bundles without loading', async () => {
  const runner = new HoaxprotektModelRunner();
  await assert.rejects(
    () => runner.loadBundle({ format: 'bad-format' }),
    (err: unknown) => err instanceof ScanError && err.code === 'INVALID_BUNDLE',
  );
  assert.equal(runner.isLoaded(), false);
  runner.dispose();
});

test('HoaxprotektModelRunner handles empty selections and non-string inputs cleanly', async () => {
  const runner = new HoaxprotektModelRunner();
  try {
    await runner.loadBundle(rawSyntheticBundle);

    await assert.rejects(
      () => runner.scanText(''),
      (err: unknown) => err instanceof ScanError && err.code === 'EMPTY_SELECTION',
    );
    await assert.rejects(
      () => runner.scanText('   \n\t  '),
      (err: unknown) => err instanceof ScanError && err.code === 'EMPTY_SELECTION',
    );
    await assert.rejects(
      () => runner.scanText(123 as unknown as string),
      (err: unknown) => err instanceof ScanError && err.code === 'INVALID_INPUT',
    );
  } finally {
    runner.dispose();
  }
});

test('HoaxprotektModelRunner reads decision threshold dynamically from the loaded bundle', async () => {
  const runner = new HoaxprotektModelRunner();
  try {
    const lowThresholdBundle = { ...rawSyntheticBundle, threshold: 0.01 };
    const highThresholdBundle = { ...rawSyntheticBundle, threshold: 0.99 };

    await runner.loadBundle(lowThresholdBundle);
    const lowResult = await runner.scanText('Pay registration fee to confirm internship');
    assert.equal(lowResult.threshold, 0.01);
    assert.equal(lowResult.label, 1);
    assert.equal(lowResult.isScreeningSignal, true);

    await runner.loadBundle(highThresholdBundle);
    const highResult = await runner.scanText('Pay registration fee to confirm internship');
    assert.equal(highResult.threshold, 0.99);
    assert.equal(highResult.label, 0);
    assert.ok(Math.abs(lowResult.probability - highResult.probability) < 1e-7);
  } finally {
    runner.dispose();
  }
});

test('toStoredScanOutcome frames results as screening signals and never persists raw text', () => {
  assert.equal(getRiskAssessment(1).verdict, 'high-risk');
  assert.equal(getRiskAssessment(0).verdict, 'low-risk');
  assert.equal(extractSourceDomain('https://jobs.example.edu/offer'), 'jobs.example.edu');
  assert.equal(extractSourceDomain('chrome://extensions'), undefined);

  const outcome = toStoredScanOutcome(
    {
      probability: 0.72,
      label: 1,
      threshold: 0.22,
      modelRound: 0,
      modelCreatedBy: 'training',
      featureSpecVersion: 'hoaxprotekt-hash-v1',
      isScreeningSignal: true,
    },
    'https://jobs.example.edu/offer',
    new Date('2026-12-31T10:00:00Z'),
  );

  assert.equal(outcome.isScreeningSignal, true);
  assert.equal(outcome.verdict, 'high-risk');
  assert.equal(outcome.threshold, 0.22);
  assert.equal(outcome.sourceDomain, 'jobs.example.edu');
  assert.equal('text' in outcome, false);
  assert.equal('selectionText' in outcome, false);
  assert.equal('features' in outcome, false);
});
