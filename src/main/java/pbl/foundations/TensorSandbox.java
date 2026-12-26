package pbl.foundations;

public class TensorSandbox {

    static void printMatrix(String title, double[][] matrix) {
        System.out.println(title);

        for (double[] row : matrix) {
            for (double value : row) {
                System.out.printf("%8.3f", value);
            }
            System.out.println();
        }

        System.out.println();
    }

    public static void main(String[] args) {

        // 1. Tensor creation
        double[][] x = {
            {1, 2, 3},
            {4, 5, 6}
        };

        printMatrix("Original tensor X (2x3):", x);

        // 2. Broadcasting
        double[] bias = {10, 20, 30};
        double[][] broadcasted = new double[2][3];

        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                broadcasted[i][j] = x[i][j] + bias[j];
            }
        }

        printMatrix(
            "After broadcasting bias [10,20,30]:",
            broadcasted
        );

        // 3. Inner product
        double[] a = {1, 2, 3};
        double[] b = {4, 5, 6};

        double innerProduct = 0;

        for (int i = 0; i < a.length; i++) {
            innerProduct += a[i] * b[i];
        }

        System.out.printf(
            "Inner product = %.1f%n%n",
            innerProduct
        );

        // 4. Reshape 2x3 -> 3x2
        double[] flat = new double[6];
        int index = 0;

        for (double[] row : x) {
            for (double value : row) {
                flat[index++] = value;
            }
        }

        double[][] reshaped = new double[3][2];
        index = 0;

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 2; j++) {
                reshaped[i][j] = flat[index++];
            }
        }

        printMatrix(
            "Reshaped tensor (3x2):",
            reshaped
        );

        // 5. Small SVD diagnostic
        double[][] matrix = {
            {3, 1},
            {1, 3}
        };

        // A^T A
        double ata00 =
            matrix[0][0] * matrix[0][0]
            + matrix[1][0] * matrix[1][0];

        double ata01 =
            matrix[0][0] * matrix[0][1]
            + matrix[1][0] * matrix[1][1];

        double ata11 =
            matrix[0][1] * matrix[0][1]
            + matrix[1][1] * matrix[1][1];

        double trace = ata00 + ata11;

        double determinant =
            ata00 * ata11 - ata01 * ata01;

        double discriminant =
            Math.sqrt(
                trace * trace
                - 4 * determinant
            );

        double lambda1 =
            (trace + discriminant) / 2.0;

        double lambda2 =
            (trace - discriminant) / 2.0;

        // Singular values = sqrt(eigenvalues of A^T A)
        double sigma1 = Math.sqrt(lambda1);
        double sigma2 = Math.sqrt(lambda2);

        System.out.println(
            "SVD diagnostic for A = [[3,1],[1,3]]"
        );

        System.out.printf(
            "Singular values: %.3f, %.3f%n",
            sigma1,
            sigma2
        );

        System.out.println(
            "\nTensor sandbox completed."
        );
    }
}
