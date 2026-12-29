import type { TrainingConfig } from '../types';
import { hashSeed } from '../engine/prng';
import type { Recipe } from '../training/datasets';
import dataset from './dataset.py?raw';
import data from './mnist.py?raw';

export function training(config: TrainingConfig, torch: boolean, head: boolean, spatial: boolean, channels: number, trailing: boolean, recipe?:Recipe, checkpoint=false) {
  const lr = config.learningRate;
  const momentum = config.momentum ?? 0.9;
  const opt = torch ? {
    sgd: `SGD(params, lr=${lr})`,
    momentum: `SGD(params, lr=${lr}, momentum=${momentum})`,
    adam: `Adam(params, lr=${lr}, eps=1e-7)`,
    rmsprop: `RMSprop(params, lr=${lr}, alpha=0.9, eps=1e-7)`,
  } : {
    sgd: `SGD(learning_rate=${lr})`,
    momentum: `SGD(learning_rate=${lr}, momentum=${momentum})`,
    adam: `Adam(learning_rate=${lr}, epsilon=1e-7)`,
    rmsprop: `RMSprop(learning_rate=${lr}, rho=0.9, epsilon=1e-7)`,
  };
  const setup = torch ? `
    model = build_model(args.weights)
    # Any optional readout is external to the exported architecture.
    head = ${head ? 'nn.Linear(' + channels + ', 10)' : 'nn.Identity()'}
    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.${opt[config.optimizer]}
    criterion = nn.CrossEntropyLoss()

    def logits(x):
        x = torch.from_numpy(x).permute(0, 3, 1, 2)
        z = model.${head ? 'forward' : 'forward_logits'}(x)
        return head(z${spatial ? '.mean(dim=(2, 3))' : ''})

    def batch(x, y, training):
        model.train(training)
        head.train(training)
        targets = torch.from_numpy(y)
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad()
            scores = logits(x)
            loss = criterion(scores, targets)
            if training:
                loss.backward()
                optimizer.step()
            return loss.item(), (scores.argmax(1) == targets).sum().item()
` : `
    model = build_model(args.weights)
    ${head ? `# Separate digit readout for a feature extractor.
    features = ${spatial ? 'layers.GlobalAveragePooling2D()(model.output)' : 'model.output'}
    classifier = keras.Model(model.inputs, layers.Dense(10)(features))` :
    trailing ? `# Reuse the same variables and skip the final softmax for fused cross-entropy.
    classifier = keras.Model(model.inputs, model.layers[-1].input)` : 'classifier = model'}
    optimizer = keras.optimizers.${opt[config.optimizer]}

    def batch(x, y, training):
        with tf.GradientTape() as tape:
            scores = classifier(x, training=training)
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=scores))
        if training:
            variables = classifier.trainable_variables
            optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        correct = tf.reduce_sum(tf.cast(tf.argmax(scores, axis=1) == y, tf.int32))
        return float(loss), int(correct)
`;
  const train=recipe?.splits.train.length??5000;
  const test=train+(recipe?.splits.val.length??1000);
  const end=test+(recipe?.splits.test.length??1000);
  const stem=recipe?'classifier':'digits';
  const save = torch ? `torch.save({"model": model.state_dict(), "head": head.state_dict()}, "${stem}.pt")
    model.eval()
    head.eval()
    with torch.no_grad():
        probabilities = logits(preprocess(images[${test}:${test+1}])).softmax(1)[0].numpy()` :
    `classifier.save("${stem}.keras")
    probabilities = tf.nn.softmax(classifier(preprocess(images[${test}:${test+1}]), training=False))[0].numpy()`;
  const seeds = Array.from({ length: config.epochs }, (_, i) => hashSeed(config.seed, i + 1));
  const source=recipe?dataset+'\n'+data.slice(data.indexOf('def batches(')):data;
  return `
${source}
${recipe?'# Use the original local files and the exported splits.json.':'# MNIST. Run with --data public/data for offline use.'}
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", ${checkpoint?'default=CHECKPOINT, ':''}help="Deep Within weights JSON")
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=${config.epochs})
    parser.add_argument("--batch-size", type=int, default=${config.batchSize})
    parser.add_argument("--samples", type=int, default=${Math.max(1,Math.floor(train * (config.trainSubsetFraction ?? 1)))})
    args = parser.parse_args()
    if not (1 <= args.samples <= ${train} and 1 <= args.batch_size <= 128 and args.epochs > 0):
        parser.error("Check sample count, batch size and epochs")
    images, labels = ${recipe?'dataset':'mnist'}(args.data)
${setup}
    def evaluate(start, stop, seed=None):
        total, correct = 0.0, 0
        for x, y in batches(images, labels, start, stop, args.batch_size, seed):
            loss, hits = batch(x, y, seed is not None)
            total += loss * len(y)
            correct += hits
        return {"loss": total / (stop - start), "accuracy": correct / (stop - start)}

    # Match browser order for each configured epoch. Extended runs use seed + epoch.
    seeds = ${JSON.stringify(seeds)}
    for epoch in range(args.epochs):
        seed = seeds[epoch] if epoch < len(seeds) else SEED + epoch + 1
        print(epoch + 1, "train", evaluate(0, args.samples, seed), "val", evaluate(${train}, ${test}))
    print("test", evaluate(${test}, ${end}))
    ${save}
    print("prediction", ${recipe?'CLASSES[probabilities.argmax()]':'int(probabilities.argmax())'}, "target", ${recipe?'CLASSES[labels['+test+']]':'labels[6000]'}, probabilities)


if __name__ == "__main__":
    main()
`;
}
