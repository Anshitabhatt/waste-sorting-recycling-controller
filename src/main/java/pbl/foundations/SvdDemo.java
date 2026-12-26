package pbl.foundations;

public class SvdDemo {

    static final int N = 8;

    // Jacobi eigen-decomposition for a symmetric matrix.
    static void jacobi(double[][] matrix, double[][] vectors) {

        for (int i = 0; i < N; i++) {
            vectors[i][i] = 1.0;
        }

        for (int sweep = 0; sweep < 60; sweep++) {

            double offDiagonal = 0;

            for (int p = 0; p < N; p++) {
                for (int q = p + 1; q < N; q++) {
                    offDiagonal += matrix[p][q] * matrix[p][q];
                }
            }

            if (offDiagonal < 1e-22) {
                break;
            }

            for (int p = 0; p < N; p++) {
                for (int q = p + 1; q < N; q++) {

                    if (Math.abs(matrix[p][q]) < 1e-18) {
                        continue;
                    }

                    double theta =
                        (matrix[q][q] - matrix[p][p])
                        / (2.0 * matrix[p][q]);

                    double t =
                        Math.signum(theta == 0 ? 1 : theta)
                        /
                        (Math.abs(theta)
                        + Math.sqrt(theta * theta + 1));

                    double c = 1.0 / Math.sqrt(t * t + 1);
                    double s = t * c;

                    double app = matrix[p][p];
                    double aqq = matrix[q][q];
                    double apq = matrix[p][q];

                    matrix[p][p] =
                        c * c * app
                        - 2 * s * c * apq
                        + s * s * aqq;

                    matrix[q][q] =
                        s * s * app
                        + 2 * s * c * apq
                        + c * c * aqq;

                    matrix[p][q] = 0;
                    matrix[q][p] = 0;

                    for (int k = 0; k < N; k++) {

                        if (k != p && k != q) {

                            double mkp = matrix[k][p];
                            double mkq = matrix[k][q];

                            matrix[k][p] = c * mkp - s * mkq;
                            matrix[p][k] = matrix[k][p];

                            matrix[k][q] = s * mkp + c * mkq;
                            matrix[q][k] = matrix[k][q];
                        }

                        double vkp = vectors[k][p];
                        double vkq = vectors[k][q];

                        vectors[k][p] = c * vkp - s * vkq;
                        vectors[k][q] = s * vkp + c * vkq;
                    }
                }
            }
        }
    }

    static double reconstructionError(
            double[][] original,
            double[][] reconstructed) {

        double squaredError = 0;
        double squaredOriginal = 0;

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {

                double difference =
                    original[i][j] - reconstructed[i][j];

                squaredError += difference * difference;
                squaredOriginal +=
                    original[i][j] * original[i][j];
            }
        }

        return Math.sqrt(
            squaredError / squaredOriginal
        );
    }

    public static void main(String[] args) {

        // Small image-like matrix:
        // smooth intensity change + diagonal pattern.
        double[][] image = new double[N][N];

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {

                image[i][j] =
                    0.5 * i
                    + 0.3 * j
                    + ((i + j) % 4 == 0 ? 2.0 : 0.0);
            }
        }

        // Compute A^T A.
        double[][] ata = new double[N][N];

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                for (int k = 0; k < N; k++) {

                    ata[i][j] +=
                        image[k][i] * image[k][j];
                }
            }
        }

        // Eigenvectors of A^T A become right singular vectors.
        double[][] v = new double[N][N];

        jacobi(ata, v);

        double[] singularValues = new double[N];

        for (int i = 0; i < N; i++) {
            singularValues[i] =
                Math.sqrt(Math.max(0, ata[i][i]));
        }

        // Sort singular values from largest to smallest.
        for (int i = 0; i < N - 1; i++) {

            int largest = i;

            for (int j = i + 1; j < N; j++) {
                if (singularValues[j]
                        > singularValues[largest]) {
                    largest = j;
                }
            }

            double temp = singularValues[i];
            singularValues[i] = singularValues[largest];
            singularValues[largest] = temp;

            for (int row = 0; row < N; row++) {
                temp = v[row][i];
                v[row][i] = v[row][largest];
                v[row][largest] = temp;
            }
        }

        System.out.println(
            "===== SVD COMPRESSION DEMO ====="
        );

        System.out.println(
            "Matrix size: 8 x 8"
        );

        System.out.println("\nSingular values:");

        for (int i = 0; i < N; i++) {
            System.out.printf(
                "sigma[%d] = %.4f%n",
                i + 1,
                singularValues[i]
            );
        }

        // Compare several low-rank reconstructions.
        int[] ranks = {1, 2, 4, 8};

        System.out.println(
            "\nLow-rank reconstruction:"
        );

        for (int rank : ranks) {

            double[][] reconstructed =
                new double[N][N];

            for (int component = 0;
                 component < rank;
                 component++) {

                double sigma =
                    singularValues[component];

                if (sigma < 1e-12) {
                    continue;
                }

                // u = A*v/sigma
                double[] u = new double[N];

                for (int i = 0; i < N; i++) {
                    for (int j = 0; j < N; j++) {

                        u[i] +=
                            image[i][j]
                            * v[j][component];
                    }

                    u[i] /= sigma;
                }

                // Add sigma * u * v^T
                for (int i = 0; i < N; i++) {
                    for (int j = 0; j < N; j++) {

                        reconstructed[i][j] +=
                            sigma
                            * u[i]
                            * v[j][component];
                    }
                }
            }

            double error =
                reconstructionError(
                    image,
                    reconstructed
                );

            System.out.printf(
                "Rank %d -> relative reconstruction error %.6f%n",
                rank,
                error
            );
        }

        System.out.println(
            "\nHigher rank keeps more singular components, "
            + "so reconstruction error decreases."
        );
    }
}
