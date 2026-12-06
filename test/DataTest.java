// Checks the CSV reader on the TEST files (smaller, so the suite stays fast).
// Reading the test files is fine here: we only check the parser, nothing is trained or tuned.
public class DataTest {
  public static void main(String[] args) throws Exception {
    double[][] X = Data.readVectors("data/fashion_mnist_test_vectors.csv");
    int[] y = Data.readLabels("data/fashion_mnist_test_labels.csv");

    Check.isTrue("10000 images", X.length == 10000);
    Check.isTrue("10000 labels", y.length == 10000);
    Check.isTrue("784 pixels per image", X[0].length == 784 && X[9999].length == 784);

    // First image: pixels 0..6 are 0, pixel 7 is 9, pixel 11 is 34 (checked with python).
    Check.close("pixel 0 = 0/255", 0.0, X[0][0], 1e-12);
    Check.close("pixel 7 = 9/255", 9 / 255.0, X[0][7], 1e-12);
    Check.close("pixel 11 = 34/255", 34 / 255.0, X[0][11], 1e-12);

    // Every pixel scaled into [0, 1], and at least one pixel reaches 1 (raw 255).
    boolean inRange = true, hasOne = false;
    for (double[] row : X) for (double v : row) {
      if (v < 0 || v > 1) inRange = false;
      if (v == 1.0) hasOne = true;
    }
    Check.isTrue("all pixels in [0, 1]", inRange);
    Check.isTrue("some pixel is exactly 1 (255/255)", hasOne);

    // Labels: first three are 0, 1, 2 and every class 0..9 appears 1000 times.
    Check.isTrue("first labels 0, 1, 2", y[0] == 0 && y[1] == 1 && y[2] == 2);
    int[] count = new int[10];
    boolean labelsInRange = true;
    for (int c : y) { if (c < 0 || c > 9) labelsInRange = false; else count[c]++; }
    Check.isTrue("labels in 0..9", labelsInRange);
    boolean balanced = true;
    for (int c : count) if (c != 1000) balanced = false;
    Check.isTrue("1000 images per class", balanced);

    Check.finish();
  }
}
