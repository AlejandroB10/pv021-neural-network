import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.Arrays;
import java.util.Random;

/**
 * Trains the network on the data in {@code data/} and writes
 * {@code train_predictions.csv} and {@code test_predictions.csv} to the project root.
 *
 * <p>Image size and number of classes are read from the data, so the same program
 * runs unchanged on other datasets saved under the same file names.
 * Hyperparameters were chosen on the validation split only; the test set is read
 * after training and used only to write its predictions.
 *
 * @author Alejandro Rafael Bordón Duarte (UČO 596461)
 * @author Héctor Balbastre Aparisi (UČO 596434)
 */
public class Main {

  private Main() {}   // entry point only, never instantiated

  static final String TRAIN_VECTORS = "data/fashion_mnist_train_vectors.csv";
  static final String TRAIN_LABELS = "data/fashion_mnist_train_labels.csv";
  static final String TEST_VECTORS = "data/fashion_mnist_test_vectors.csv";

  static final long SEED = 42;
  static final int HIDDEN = 128;          // neurons in the hidden layer
  static final int EPOCHS = 20;
  static final int BATCH_SIZE = 64;       // |T|, examples per minibatch
  static final double EPS0 = 0.0005;      // initial learning rate; with momentum the effective step is EPS0 / (1 - ALPHA) = 0.005
  static final double ALPHA = 0.9;        // momentum (slide 122)
  static final double S = 10;             // power scheduling (slide 125): eps halves after S epochs

  /** Fisher-Yates shuffle: every permutation of {@code a} is equally likely. */
  static void shuffle(int[] a, Random rnd) {
    for (int i = a.length - 1; i > 0; i--) {
      int j = rnd.nextInt(i + 1);   // random position in 0..i
      int tmp = a[i];
      a[i] = a[j];
      a[j] = tmp;
    }
  }

  /** Predicted class: index of the largest output. */
  static int predict(Network net, double[] x) {
    double[] out = net.forward(x);
    int best = 0;
    for (int i = 1; i < out.length; i++) {
      if (out[i] > out[best]) best = i;
    }
    return best;
  }

  /** Fraction of the examples listed in {@code idx} that are classified correctly. */
  static double accuracy(Network net, double[][] X, int[] y, int[] idx) {
    int correct = 0;
    for (int k : idx) {
      if (predict(net, X[k]) == y[k]) correct++;
    }
    return (double) correct / idx.length;
  }

  /** Writes one predicted class per line, in the order of {@code X} (the file order). */
  static void writePredictions(Network net, double[][] X, String path) throws IOException {
    try (PrintWriter out = new PrintWriter(new BufferedWriter(new FileWriter(path)))) {
      for (double[] x : X) {
        out.println(predict(net, x));
      }
    }
  }

  /**
   * Reads the data, trains the network and writes both prediction files.
   *
   * @param args not used ({@code run.sh} passes no arguments)
   * @throws IOException if a data file cannot be read or a prediction file cannot be written
   */
  public static void main(String[] args) throws IOException {
    long t0 = System.nanoTime();

    double[][] X = Data.readVectors(TRAIN_VECTORS);
    int[] y = Data.readLabels(TRAIN_LABELS);

    // Labels go from 0 to nClasses - 1, so the number of classes is the largest label + 1.
    int nIn = X[0].length;
    int nClasses = 0;
    for (int label : y) nClasses = Math.max(nClasses, label + 1);
    System.out.printf("data: %d images, %d inputs, %d classes%n", X.length, nIn, nClasses);

    // Validation split: 10 % of the training file, chosen at random.
    // The split uses indices, so X and y are never copied or reordered.
    Random rnd = new Random(SEED);
    int[] idx = new int[X.length];
    for (int i = 0; i < idx.length; i++) idx[i] = i;
    shuffle(idx, rnd);
    int nVal = X.length / 10;
    int[] val = Arrays.copyOfRange(idx, 0, nVal);
    int[] train = Arrays.copyOfRange(idx, nVal, idx.length);

    Network net = new Network(true, nIn, HIDDEN, nClasses);
    net.initHe(rnd);

    // Minibatch SGD (slide 97): forward + backward for every example of a minibatch,
    // then one update with the summed gradient.
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
      double eps = EPS0 / (1 + epoch / S);
      shuffle(train, rnd);
      for (int start = 0; start < train.length; start += BATCH_SIZE) {
        int end = Math.min(start + BATCH_SIZE, train.length);   // the last minibatch may be smaller
        for (int t = start; t < end; t++) {
          int k = train[t];
          net.forward(X[k]);
          double[] d = new double[nClasses];   // one-hot desired output
          d[y[k]] = 1;
          net.backward(d);
        }
        net.update(eps, ALPHA);
      }

      System.out.printf("epoch %2d  val acc %.4f  time %.1f s%n",
          epoch + 1, accuracy(net, X, y, val), (System.nanoTime() - t0) / 1e9);
    }

    // Final predictions on the whole training file, unshuffled. The test vectors
    // are read only here, after training, and are used only for prediction.
    writePredictions(net, X, "train_predictions.csv");
    double[][] testX = Data.readVectors(TEST_VECTORS);
    writePredictions(net, testX, "test_predictions.csv");
    System.out.printf("done in %.1f s%n", (System.nanoTime() - t0) / 1e9);
  }
}
