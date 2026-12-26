package pbl.foundations;

public class GradientCheck {

    static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    static double loss(double w, double x, double y) {

        double prediction = sigmoid(w * x);

        return -(
            y * Math.log(prediction + 1e-12)
            + (1 - y) * Math.log(1 - prediction + 1e-12)
        );
    }

    public static void main(String[] args) {

        double w = 0.5;
        double x = 1.0;
        double y = 1.0;

        double epsilon = 1e-5;

        // Gradient calculated using backpropagation
        double prediction = sigmoid(w * x);

        double analytical =
                (prediction - y) * x;

        // Gradient estimated using central difference
        double numerical =
                (
                    loss(w + epsilon, x, y)
                    - loss(w - epsilon, x, y)
                )
                / (2 * epsilon);

        double difference =
                Math.abs(analytical - numerical);

        System.out.printf(
            "Analytical gradient : %.8f%n",
            analytical
        );

        System.out.printf(
            "Numerical gradient  : %.8f%n",
            numerical
        );

        System.out.printf(
            "Difference          : %.10f%n",
            difference
        );

        if (difference < 1e-6) {
            System.out.println("GRADIENT CHECK PASSED");
        } else {
            System.out.println("GRADIENT CHECK FAILED");
        }
    }
}
