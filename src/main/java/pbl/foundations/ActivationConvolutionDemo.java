package pbl.foundations;

public class ActivationConvolutionDemo {

    static double step(double x) {
        return x >= 0 ? 1.0 : 0.0;
    }

    static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    static double tanh(double x) {
        return Math.tanh(x);
    }

    static double relu(double x) {
        return Math.max(0, x);
    }

    static void activationDemo() {

        double[] values = {-2, -1, 0, 1, 2};

        System.out.println("ACTIVATION FUNCTIONS");
        System.out.println(
            "x       Step    Sigmoid     Tanh      ReLU"
        );

        for (double x : values) {

            System.out.printf(
                "%4.1f    %5.1f     %.4f    %7.4f    %.1f%n",
                x,
                step(x),
                sigmoid(x),
                tanh(x),
                relu(x)
            );
        }

        System.out.println();
        System.out.println(
            "Step: hard threshold; not suitable for gradient descent."
        );

        System.out.println(
            "Sigmoid: smooth output between 0 and 1."
        );

        System.out.println(
            "Tanh: smooth output between -1 and 1."
        );

        System.out.println(
            "ReLU: keeps positive values and sets negatives to zero."
        );
    }

    static void convolutionDemo() {

        // 5x5 image containing a vertical edge.
        double[][] image = {
            {0, 0, 0, 1, 1},
            {0, 0, 0, 1, 1},
            {0, 0, 0, 1, 1},
            {0, 0, 0, 1, 1},
            {0, 0, 0, 1, 1}
        };

        // Simple vertical-edge detector.
        double[][] kernel = {
            {-1, 0, 1},
            {-1, 0, 1},
            {-1, 0, 1}
        };

        int outputRows =
            image.length - kernel.length + 1;

        int outputCols =
            image[0].length - kernel[0].length + 1;

        double[][] output =
            new double[outputRows][outputCols];

        for (int i = 0; i < outputRows; i++) {

            for (int j = 0; j < outputCols; j++) {

                double sum = 0;

                for (int ki = 0;
                     ki < kernel.length;
                     ki++) {

                    for (int kj = 0;
                         kj < kernel[0].length;
                         kj++) {

                        sum +=
                            image[i + ki][j + kj]
                            * kernel[ki][kj];
                    }
                }

                output[i][j] = sum;
            }
        }

        System.out.println();
        System.out.println("2D CONVOLUTION");
        System.out.println(
            "3x3 vertical-edge kernel applied to a 5x5 image:"
        );

        for (double[] row : output) {

            for (double value : row) {
                System.out.printf("%6.1f", value);
            }

            System.out.println();
        }

        System.out.println();
        System.out.println(
            "Large responses appear where the vertical edge is present."
        );
    }

    public static void main(String[] args) {

        System.out.println(
            "===== ACTIVATION + CONVOLUTION DEMO ====="
        );

        activationDemo();
        convolutionDemo();
    }
}
