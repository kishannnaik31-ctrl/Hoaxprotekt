
import * as tf from '@tensorflow/tfjs';
import { FEATURE_DIM } from '../features.ts';
import { ensureTfjsBackend } from '../tfjsRuntime.ts';

export interface TrainingParityFixture {
  model: {
    feature_dim: number;
    initial_weights: {
      kernel: number[];
      bias: number;
    };
  };
  training_config: {
    learning_rate: number;
    epochs: number;
    batch_size: number;
    class_weights: Record<string, number>;
    batch_ordering: {
      flat_permutation: number[];
    };
  };
  dataset: {
    features_shape: number[];
    labels_shape: number[];
    features: number[][];
    labels: number[];
  };
  expected: {
    initial_weighted_loss: number;
    final_weighted_loss: number;
    fit_epoch_weighted_loss: number;
    final_weights: {
      kernel: number[];
      bias: number;
    };
  };
  parity_tolerance: {
    recommended_max_abs_diff: number;
  };
}

export interface TrainingParityResult {
  initialWeightedLoss: number;
  finalWeightedLoss: number;
  fitEpochWeightedLoss: number;
  kernel: number[];
  bias: number;
  maxKernelDifference: number;
  biasDifference: number;
  initialLossDifference: number;
  finalLossDifference: number;
  fitLossDifference: number;
  passed: boolean;
}

function validateFixture(f: TrainingParityFixture): void {
  const n = f.dataset.features.length;

  if (f.model.feature_dim !== FEATURE_DIM) {
    throw new Error('Fixture feature dimension mismatch');
  }

  if (n !== 50 || f.dataset.labels.length !== n) {
    throw new Error('Expected exactly 50 feature rows and labels');
  }

  if (
    f.dataset.features_shape[0] !== n ||
    f.dataset.features_shape[1] !== FEATURE_DIM
  ) {
    throw new Error('Invalid feature matrix shape');
  }

  if (
    f.dataset.labels_shape[0] !== n ||
    f.model.initial_weights.kernel.length !== FEATURE_DIM
  ) {
    throw new Error('Invalid labels shape or initial kernel length');
  }

  if (f.training_config.batch_ordering.flat_permutation.length !== n) {
    throw new Error('Invalid batch permutation length');
  }

  if (
    !Number.isFinite(f.model.initial_weights.bias) ||
    !Number.isFinite(f.training_config.learning_rate) ||
    f.training_config.learning_rate <= 0 ||
    !Number.isInteger(f.training_config.batch_size) ||
    f.training_config.batch_size <= 0 ||
    !Number.isInteger(f.training_config.epochs) ||
    f.training_config.epochs <= 0
  ) {
    throw new Error('Invalid model or training configuration');
  }

  const seen = new Set<number>();

  for (const index of f.training_config.batch_ordering.flat_permutation) {
    if (
      !Number.isInteger(index) ||
      index < 0 ||
      index >= n ||
      seen.has(index)
    ) {
      throw new Error(
        'Batch permutation must contain every row exactly once',
      );
    }

    seen.add(index);
  }

  for (const row of f.dataset.features) {
    if (
      row.length !== FEATURE_DIM ||
      row.some(value => !Number.isFinite(value))
    ) {
      throw new Error('Invalid or non-finite feature row');
    }
  }

  if (f.dataset.labels.some(label => label !== 0 && label !== 1)) {
    throw new Error('Labels must be binary');
  }

  for (const label of ['0', '1']) {
    const weight = f.training_config.class_weights[label];

    if (!Number.isFinite(weight) || weight <= 0) {
      throw new Error(`Invalid class weight for label ${label}`);
    }
  }

  if (
    f.expected.final_weights.kernel.length !== FEATURE_DIM ||
    !Number.isFinite(f.expected.final_weights.bias)
  ) {
    throw new Error('Invalid expected final weights');
  }
}

async function weightedBce(
  model: tf.Sequential,
  features: tf.Tensor2D,
  labels: number[],
  classWeights: Record<string, number>,
): Promise<number> {
  const output = model.predict(features);
  const prediction = Array.isArray(output) ? output[0] : output;

  try {
    const probabilities = await prediction.data();
    let total = 0;

    for (let i = 0; i < labels.length; i++) {
      const p = Math.min(
        1 - 1e-7,
        Math.max(1e-7, probabilities[i]),
      );

      const y = labels[i];
      const weight = classWeights[String(y)];

      total += weight * (
        -y * Math.log(p) -
        (1 - y) * Math.log(1 - p)
      );
    }

    return total / labels.length;
  } finally {
    prediction.dispose();
  }
}

export async function trainParityFixture(
  fixture: TrainingParityFixture,
): Promise<TrainingParityResult> {
  validateFixture(fixture);

  await ensureTfjsBackend();

  const config = fixture.training_config;
  const rows = fixture.dataset.features;
  const labels = fixture.dataset.labels;
  const permutation = config.batch_ordering.flat_permutation;

  const originalX = tf.tensor2d(
    rows,
    [rows.length, FEATURE_DIM],
    'float32',
  );

  const originalY = labels.slice();

  const orderedRows = permutation.map(index => rows[index]);
  const orderedLabels = permutation.map(index => labels[index]);

  const trainingX = tf.tensor2d(
    orderedRows,
    [orderedRows.length, FEATURE_DIM],
    'float32',
  );

  const trainingY = tf.tensor2d(
    orderedLabels,
    [orderedLabels.length, 1],
    'float32',
  );

  const model = tf.sequential({
    name: 'hoaxprotekt_e3_parity',
  });

  model.add(
    tf.layers.dense({
      name: 'logit',
      units: 1,
      activation: 'sigmoid',
      useBias: true,
      inputShape: [FEATURE_DIM],
    }),
  );

  const initialKernel = tf.tensor2d(
    fixture.model.initial_weights.kernel,
    [FEATURE_DIM, 1],
    'float32',
  );

  const initialBias = tf.tensor1d(
    [fixture.model.initial_weights.bias],
    'float32',
  );

  try {
    model.layers[0].setWeights([
      initialKernel,
      initialBias,
    ]);
  } finally {
    initialKernel.dispose();
    initialBias.dispose();
  }

  try {
    model.compile({
      optimizer: tf.train.sgd(config.learning_rate),
      loss: 'binaryCrossentropy',
    });

    const initialWeightedLoss = await weightedBce(
      model,
      originalX,
      originalY,
      config.class_weights,
    );

    const history = await model.fit(
      trainingX,
      trainingY,
      {
        epochs: config.epochs,
        batchSize: config.batch_size,
        shuffle: false,
        classWeight: {
          0: config.class_weights['0'],
          1: config.class_weights['1'],
        },
        verbose: 0,
      },
    );

    const fitEpochWeightedLoss = Number(
      history.history.loss?.[0],
    );

    if (!Number.isFinite(fitEpochWeightedLoss)) {
      throw new Error(
        'TensorFlow.js did not return a valid training loss',
      );
    }

    const finalWeightedLoss = await weightedBce(
      model,
      originalX,
      originalY,
      config.class_weights,
    );

    // Read trained weights without disposing model-owned variables.
    const weights = model.layers[0].getWeights();

    const [kernelData, biasData] = await Promise.all([
      weights[0].data(),
      weights[1].data(),
    ]);

    const kernel = Array.from(kernelData);
    const bias = biasData[0];

    const expected = fixture.expected;

    let maxKernelDifference = 0;

    for (let i = 0; i < FEATURE_DIM; i++) {
      maxKernelDifference = Math.max(
        maxKernelDifference,
        Math.abs(
          kernel[i] - expected.final_weights.kernel[i],
        ),
      );
    }

    const biasDifference = Math.abs(
      bias - expected.final_weights.bias,
    );

    const initialLossDifference = Math.abs(
      initialWeightedLoss - expected.initial_weighted_loss,
    );

    const finalLossDifference = Math.abs(
      finalWeightedLoss - expected.final_weighted_loss,
    );

    const fitLossDifference = Math.abs(
      fitEpochWeightedLoss - expected.fit_epoch_weighted_loss,
    );

    const tolerance =
      fixture.parity_tolerance.recommended_max_abs_diff;

    return {
      initialWeightedLoss,
      finalWeightedLoss,
      fitEpochWeightedLoss,
      kernel,
      bias,
      maxKernelDifference,
      biasDifference,
      initialLossDifference,
      finalLossDifference,
      fitLossDifference,

      passed:
        maxKernelDifference <= tolerance &&
        biasDifference <= tolerance &&
        initialLossDifference <= tolerance &&
        finalLossDifference <= tolerance &&
        fitLossDifference <= tolerance &&
        finalWeightedLoss < initialWeightedLoss,
    };
  } finally {
    model.dispose();
    originalX.dispose();
    trainingX.dispose();
    trainingY.dispose();
  }
}
