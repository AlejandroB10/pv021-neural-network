import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

// Reads the Fashion-MNIST CSV files.
//   *_vectors.csv: one image per line, 784 integers 0..255 separated by commas.
//   *_labels.csv:  one integer 0..9 per line (the class of the image on the same line).
public class Data {

  // Reads a vectors file and scales every pixel to [0, 1] (pixel / 255).
  // Returns one double[] per line, in file order (never shuffled here).
  public static double[][] readVectors(String path) throws IOException {
    List<double[]> rows = new ArrayList<>();
    try (BufferedReader in = new BufferedReader(new FileReader(path), 1 << 20)) {
      String line;
      while ((line = in.readLine()) != null) {
        if (line.isEmpty()) continue;
        rows.add(parseRow(line));
      }
    }
    return rows.toArray(new double[0][]);
  }

  // Reads a labels file: one integer per line.
  public static int[] readLabels(String path) throws IOException {
    List<Integer> labels = new ArrayList<>();
    try (BufferedReader in = new BufferedReader(new FileReader(path))) {
      String line;
      while ((line = in.readLine()) != null) {
        line = line.trim();
        if (line.isEmpty()) continue;
        labels.add(Integer.parseInt(line));
      }
    }
    int[] out = new int[labels.size()];
    for (int i = 0; i < out.length; i++) out[i] = labels.get(i);
    return out;
  }

  // Parses "0,0,4,255,..." without String.split (much faster on 60 000 lines):
  // walks the characters, building each integer digit by digit.
  private static double[] parseRow(String line) {
    int count = 1;
    for (int i = 0; i < line.length(); i++) if (line.charAt(i) == ',') count++;
    double[] row = new double[count];
    int value = 0, k = 0;
    for (int i = 0; i < line.length(); i++) {
      char c = line.charAt(i);
      if (c == ',') {
        row[k++] = value / 255.0;
        value = 0;
      } else if (c >= '0' && c <= '9') {
        value = value * 10 + (c - '0');
      }
    }
    row[k] = value / 255.0;
    return row;
  }
}
