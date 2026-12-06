/**
 * Checks the CSV reader on the Fashion-MNIST training files.
 * The test files are never read by the test suite.
 */
public class DataTest {
  public static void main(String[] args) throws Exception {
    double[][] X = Data.readVectors("data/fashion_mnist_train_vectors.csv");
    int[] y = Data.readLabels("data/fashion_mnist_train_labels.csv");

    Check.isTrue("60000 images", X.length == 60000);
    Check.isTrue("60000 labels", y.length == 60000);
    Check.isTrue("784 pixels per image", X[0].length == 784 && X[59999].length == 784);

    // Raw values of the first image, read from the CSV: pixel 0 is 0, pixel 88 is 4, pixel 94 is 62.
    Check.close("pixel 0 = 0/255", 0.0, X[0][0], 1e-12);
    Check.close("pixel 88 = 4/255", 4 / 255.0, X[0][88], 1e-12);
    Check.close("pixel 94 = 62/255", 62 / 255.0, X[0][94], 1e-12);

    // Every pixel scaled into [0, 1], and at least one pixel reaches 1 (raw 255).
    boolean inRange = true, hasOne = false;
    for (double[] row : X) for (double v : row) {
      if (v < 0 || v > 1) inRange = false;
      if (v == 1.0) hasOne = true;
    }
    Check.isTrue("all pixels in [0, 1]", inRange);
    Check.isTrue("some pixel is exactly 1 (255/255)", hasOne);

    // Labels: the first three are 2, 9, 6 and every class 0..9 appears 6000 times.
    Check.isTrue("first labels 2, 9, 6", y[0] == 2 && y[1] == 9 && y[2] == 6);
    int[] count = new int[10];
    boolean labelsInRange = true;
    for (int c : y) { if (c < 0 || c > 9) labelsInRange = false; else count[c]++; }
    Check.isTrue("labels in 0..9", labelsInRange);
    boolean balanced = true;
    for (int c : count) if (c != 6000) balanced = false;
    Check.isTrue("6000 images per class", balanced);

    Check.finish();
  }
}
