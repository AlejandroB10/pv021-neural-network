import java.util.Random;

// Training program for Fashion-MNIST (run.sh calls this class).
public class Main {

  // Fisher-Yates shuffle: every permutation of a is equally likely.
  // Walk from the end; swap position i with a random position j in 0..i.
  static void shuffle(int[] a, Random rnd) {
    for (int i = a.length - 1; i > 0; i--) {
      int j = rnd.nextInt(i + 1);      // random position in 0..i
      int tmp = a[i];
      a[i] = a[j];
      a[j] = tmp;
    }
  }

  // Predicted class = index of the largest output (softmax keeps the order of xi).
  static int predict(Network net, double[] x) {
    double[] out = net.forward(x);
    int best = 0;
    for (int i = 1; i < out.length; i++) {
      if (out[i] > out[best]) best = i;
    }
    return best;
  }

  // Fraction of the images in idx whose predicted class equals the label.
  static double accuracy(Network net, double[][] X, int[] y, int[] idx) {
    int correct = 0;
    for (int k : idx) {
      if (predict(net, X[k]) == y[k]) correct++;
    }
    return (double) correct / idx.length;
  }

  // One predicted class per line, in the same order as the input file (never shuffled).
  static void writePredictions(Network net, double[][] X, String path) throws java.io.IOException {
    try (java.io.PrintWriter out = new java.io.PrintWriter(
        new java.io.BufferedWriter(new java.io.FileWriter(path)))) {
      for (double[] x : X) {
        out.println(predict(net, x));
      }
    }
  }

  public static void main(String[] args) throws Exception {
    long t0 = System.nanoTime();

    // STEP 1. Read the training data (Data.readVectors / Data.readLabels).
    double[][] X = Data.readVectors("data/fashion_mnist_train_vectors.csv");
    int[] y = Data.readLabels("data/fashion_mnist_train_labels.csv");

    // Sizes come from the data, never hard-coded, so the same program also works
    // on other similar datasets (other image size or number of classes).
    //   nIn      = pixels per image (784 for 28 x 28).
    //   nClasses = largest label + 1 (labels go from 0 to nClasses - 1).
    int nIn = X[0].length;
    int nClasses = 0;
    for (int label : y) nClasses = Math.max(nClasses, label + 1);
    System.out.printf("data: %d images, %d inputs, %d classes%n", X.length, nIn, nClasses);

    // STEP 2. Validation split: shuffle the indices once with a fixed seed,
    //   first 10 % -> validation (6000 of 60000), the rest -> training.
    int[] idx = new int[X.length];
    for (int i = 0; i < idx.length; i++) idx[i] = i;
    Random rnd = new Random(42);
    shuffle(idx, rnd);

    int nVal = X.length / 10;   // 10 % of the training file
    int[] val = java.util.Arrays.copyOfRange(idx, 0, nVal);
    int[] train = java.util.Arrays.copyOfRange(idx, nVal, idx.length);

    // STEP 3. Create the classifier network and initialise it with initHe.
    Network net = new Network(true, nIn, 128, nClasses);
    net.initHe(rnd);

    // STEP 4. Training loop: for every epoch, shuffle the training indices,
    //   walk them in minibatches T; for every k in T forward + backward, then one update.
    int epochs = 20;
    int batchSize = 64;
    double eps0 = 0.0005;  // initial learning rate (with momentum: effective step eps0 / (1 - alpha) = 0.005)
    double alpha = 0.9;    // momentum (slide 122), 0 < alpha < 1
    double s = 10;         // power scheduling (slide 125): after s epochs eps = eps0 / 2
    for (int epoch = 0; epoch < epochs; epoch++) {
      double eps = eps0 / (1 + epoch / s);
      shuffle(train, rnd);
      for (int start = 0; start < train.length; start += batchSize) {
        int end = Math.min(start + batchSize, train.length);   // last minibatch is smaller
        for (int t = start; t < end; t++) {
          int k = train[t];
          net.forward(X[k]);
          double[] d = new double[nClasses];   // desired output d_k: one 1 at the correct class
          d[y[k]] = 1;
          net.backward(d);
        }
        net.update(eps, alpha);
      } // end of the loop over minibatches

      // STEP 5 (per epoch): validation accuracy and elapsed time.
      double acc = accuracy(net, X, y, val);
      System.out.printf("epoch %2d  val acc %.4f  time %.1f s%n",
          epoch + 1, acc, (System.nanoTime() - t0) / 1e9);
    } // end of the loop over epochs

    // STEP 6. Final predictions. The test set is read only now, after training,
    //   and used only to predict (never for training, validation or tuning).
    writePredictions(net, X, "train_predictions.csv");
    double[][] testX = Data.readVectors("data/fashion_mnist_test_vectors.csv");
    writePredictions(net, testX, "test_predictions.csv");
    System.out.printf("done in %.1f s%n", (System.nanoTime() - t0) / 1e9);
  }
}
