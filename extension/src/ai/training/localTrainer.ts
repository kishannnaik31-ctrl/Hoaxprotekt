import * as tf from '@tensorflow/tfjs';
import { extractFeatures } from '../features.ts';
import {
  classifyProbability,
  predictProbability,
  validateBundle,
  type ModelBundle,
} from '../inference.ts';
import { buildTfjsModel, ensureTfjsBackend } from '../tfjsRuntime.ts';

export interface VerifiedTrainingExample {
  text: string;
  label: 0 | 1;
  verified: true;
}

export interface LocalTrainingMetrics {
  loss: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  examples: number;
}

export interface LocalTrainingResult {
  candidate: ModelBundle;
  baseline: LocalTrainingMetrics;
  validation: LocalTrainingMetrics;
  trainingExamples: number;
  validationExamples: number;
  recommended: boolean;
  reason: string;
}

const CONFIG = {
  validationFraction: 0.2,
  minimumExamplesPerClass: 10,
  minimumTrainingExamplesPerClass: 3,
  learningRate: 0.001,
  epochs: 20,
  batchSize: 16,
  seed: 42,
} as const;

function validateExamples(examples: VerifiedTrainingExample[]): void {
  if (!Array.isArray(examples)) {
    throw new Error('Training examples must be an array');
  }

  const counts = { 0: 0, 1: 0 };
  const seen = new Set<string>();

  for (const [index, example] of examples.entries()) {
    if (
      !example ||
      typeof example !== 'object' ||
      typeof example.text !== 'string' ||
      example.verified !== true ||
      (example.label !== 0 && example.label !== 1)
    ) {
      throw new Error(`Invalid or unverified training example at index ${index}`);
    }

    const text = example.text.trim();

    if (!text || text.length > 20_000) {
      throw new Error(`Training example ${index} has invalid text length`);
    }

    const key = text.normalize('NFKC').toLowerCase();

    if (seen.has(key)) {
      throw new Error('Duplicate training examples are not allowed');
    }

    seen.add(key);
    counts[example.label]++;
  }

  for (const label of [0, 1] as const) {
    if (counts[label] < CONFIG.minimumExamplesPerClass) {
      throw new Error(
        `At least ${CONFIG.minimumExamplesPerClass} verified examples per class are required`,
      );
    }
  }
}

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;

  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle<T>(items: T[], random: () => number): T[] {
  const result = items.slice();

  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }

  return result;
}

function stratifiedSplit(examples: VerifiedTrainingExample[]) {
  const random = seededRandom(CONFIG.seed);
  const training: VerifiedTrainingExample[] = [];
  const validation: VerifiedTrainingExample[] = [];

  for (const label of [0, 1] as const) {
    const group = shuffle(
      examples.filter(example => example.label === label),
      random,
    );

    const validationCount = Math.max(
      2,
      Math.floor(group.length * CONFIG.validationFraction),
    );

    if (
      group.length - validationCount <
      CONFIG.minimumTrainingExamplesPerClass
    ) {
      throw new Error(`Not enough label ${label} examples for a safe split`);
    }

    validation.push(...group.slice(0, validationCount));
    training.push(...group.slice(validationCount));
  }

  return {
    training: shuffle(training, random),
    validation: shuffle(validation, random),
  };
}

function calculateMetrics(
  probabilities: number[],
  labels: number[],
  threshold: number,
): LocalTrainingMetrics {
  let loss = 0;
  let correct = 0;
  let truePositive = 0;
  let falsePositive = 0;
  let falseNegative = 0;

  for (let i = 0; i < labels.length; i++) {
    const probability = Math.min(
      1 - 1e-7,
      Math.max(1e-7, probabilities[i]),
    );

    const label = labels[i];
    const prediction = classifyProbability(probability, threshold);

    loss +=
      -label * Math.log(probability) -
      (1 - label) * Math.log(1 - probability);

    if (prediction === label) correct++;
    if (prediction === 1 && label === 1) truePositive++;
    if (prediction === 1 && label === 0) falsePositive++;
    if (prediction === 0 && label === 1) falseNegative++;
  }

  const precision =
    truePositive + falsePositive === 0
      ? 0
      : truePositive / (truePositive + falsePositive);

  const recall =
    truePositive + falseNegative === 0
      ? 0
      : truePositive / (truePositive + falseNegative);

  const f1 =
    precision + recall === 0
      ? 0
      : (2 * precision * recall) / (precision + recall);

  return {
    loss: loss / labels.length,
    accuracy: correct / labels.length,
    precision,
    recall,
    f1,
    examples: labels.length,
  };
}

export async function trainLocalCandidate(
  activeBundleInput: unknown,
  examples: VerifiedTrainingExample[],
): Promise<LocalTrainingResult> {
  const activeBundle = validateBundle(activeBundleInput);
  validateExamples(examples);

  await ensureTfjsBackend();

  const split = stratifiedSplit(examples);

  const trainingFeatures = split.training.map(example =>
    extractFeatures(example.text),
  );

  const validationFeatures = split.validation.map(example =>
    extractFeatures(example.text),
  );

  const trainingLabels = split.training.map(example => example.label);
  const validationLabels = split.validation.map(example => example.label);

  const classCounts = {
    0: trainingLabels.filter(label => label === 0).length,
    1: trainingLabels.filter(label => label === 1).length,
  };

  const totalTraining = trainingLabels.length;

  const classWeights = {
    0: totalTraining / (2 * classCounts[0]),
    1: totalTraining / (2 * classCounts[1]),
  };

  const baseline = calculateMetrics(
    validationFeatures.map(features =>
      predictProbability(features, activeBundle),
    ),
    validationLabels,
    activeBundle.threshold,
  );

  const model = buildTfjsModel(activeBundle);

  const x = tf.tensor2d(
    trainingFeatures.map(features => Array.from(features)),
    [trainingFeatures.length, activeBundle.feature_dim],
    'float32',
  );

  const y = tf.tensor2d(
    trainingLabels.map(label => [label]),
    [trainingLabels.length, 1],
    'float32',
  );

  try {
    model.compile({
      optimizer: tf.train.adam(CONFIG.learningRate),
      loss: 'binaryCrossentropy',
    });

    await model.fit(x, y, {
      epochs: CONFIG.epochs,
      batchSize: Math.min(CONFIG.batchSize, trainingLabels.length),
      shuffle: false,
      classWeight: {
        0: classWeights[0],
        1: classWeights[1],
      },
      verbose: 0,
    });

    const weights = model.layers[0].getWeights();

    const [kernelData, biasData] = await Promise.all([
      weights[0].data(),
      weights[1].data(),
    ]);

    const candidate = validateBundle({
      ...activeBundle,
      weights: {
        kernel: Array.from(kernelData),
        bias: biasData[0],
      },
      metadata: {
        round: activeBundle.metadata.round,
        created_by: 'training',
        notes:
          'Locally trained candidate. Requires explicit review and approval before activation.',
      },
    });

    const validation = calculateMetrics(
      validationFeatures.map(features =>
        predictProbability(features, candidate),
      ),
      validationLabels,
      candidate.threshold,
    );

    const recommended =
      validation.loss < baseline.loss &&
      validation.f1 >= baseline.f1;

    return {
      candidate,
      baseline,
      validation,
      trainingExamples: trainingLabels.length,
      validationExamples: validationLabels.length,
      recommended,
      reason: recommended
        ? 'Validation loss improved and F1 did not decrease. Candidate is eligible for human review only.'
        : 'Candidate did not satisfy validation improvement criteria. Keep the active model unchanged.',
    };
  } finally {
    model.dispose();
    x.dispose();
    y.dispose();
  }
}
