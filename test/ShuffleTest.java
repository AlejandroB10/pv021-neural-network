import java.util.Random;

// Main.shuffle must return a permutation (every index exactly once),
// be reproducible with the same seed, and actually move things.
public class ShuffleTest {
  public static void main(String[] args) {
    int n = 60000;
    int[] a = identity(n);
    Main.shuffle(a, new Random(42));

    boolean[] seen = new boolean[n];
    boolean permutation = true;
    for (int v : a) {
      if (v < 0 || v >= n || seen[v]) permutation = false;
      else seen[v] = true;
    }
    Check.isTrue("every index appears exactly once", permutation);

    int[] b = identity(n);
    Main.shuffle(b, new Random(42));
    Check.isTrue("same seed -> same order", java.util.Arrays.equals(a, b));

    int fixed = 0;
    for (int i = 0; i < n; i++) if (a[i] == i) fixed++;
    Check.isTrue("almost nothing stays in place (" + fixed + " of " + n + ")", fixed < 20);

    Check.finish();
  }

  static int[] identity(int n) {
    int[] a = new int[n];
    for (int i = 0; i < n; i++) a[i] = i;
    return a;
  }
}
