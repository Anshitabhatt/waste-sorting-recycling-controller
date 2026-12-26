package pbl.foundations;

import java.util.Random;

public class OptimizerComparison {

    static final double[][] X = {
        {0,0}, {0,1}, {1,0}, {1,1}
    };

    static final double[] Y = {0,1,1,0};

    static final int H = 4;
    static final double LR = 0.1;
    static final double BETA = 0.9;
    static final int EPOCHS = 5000;

    static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    static class Model {
        double[][] w1 = new double[H][2];
        double[] b1 = new double[H];
        double[] w2 = new double[H];
        double b2 = 0;

        Model() {
            Random rnd = new Random(42);

            for (int j = 0; j < H; j++) {
                w1[j][0] = rnd.nextGaussian();
                w1[j][1] = rnd.nextGaussian();
                w2[j] = rnd.nextGaussian();
            }
        }
    }

    static class Grad {
        double[][] w1 = new double[H][2];
        double[] b1 = new double[H];
        double[] w2 = new double[H];
        double b2;
    }

    static double loss(Model m) {
        double total = 0;

        for (int i = 0; i < X.length; i++) {
            double[] h = new double[H];
            double z = m.b2;

            for (int j = 0; j < H; j++) {
                h[j] = sigmoid(
                    m.w1[j][0] * X[i][0] +
                    m.w1[j][1] * X[i][1] +
                    m.b1[j]
                );

                z += m.w2[j] * h[j];
            }

            double p = sigmoid(z);

            total += -(Y[i] * Math.log(p + 1e-12)
                    + (1 - Y[i]) * Math.log(1 - p + 1e-12));
        }

        return total / X.length;
    }

    static Grad batchGradient(Model m) {
        Grad g = new Grad();

        for (int i = 0; i < X.length; i++) {

            double[] h = new double[H];
            double z = m.b2;

            for (int j = 0; j < H; j++) {
                h[j] = sigmoid(
                    m.w1[j][0] * X[i][0] +
                    m.w1[j][1] * X[i][1] +
                    m.b1[j]
                );

                z += m.w2[j] * h[j];
            }

            double p = sigmoid(z);
            double dz = p - Y[i];

            for (int j = 0; j < H; j++) {

                double oldW2 = m.w2[j];

                g.w2[j] += dz * h[j];

                double dh = dz * oldW2;
                double dzj = dh * h[j] * (1 - h[j]);

                g.w1[j][0] += dzj * X[i][0];
                g.w1[j][1] += dzj * X[i][1];
                g.b1[j] += dzj;
            }

            g.b2 += dz;
        }

        for (int j = 0; j < H; j++) {
            g.w1[j][0] /= X.length;
            g.w1[j][1] /= X.length;
            g.b1[j] /= X.length;
            g.w2[j] /= X.length;
        }

        g.b2 /= X.length;

        return g;
    }

    static Grad sampleGradient(Model m, int i) {
        Grad g = new Grad();

        double[] h = new double[H];
        double z = m.b2;

        for (int j = 0; j < H; j++) {
            h[j] = sigmoid(
                m.w1[j][0] * X[i][0] +
                m.w1[j][1] * X[i][1] +
                m.b1[j]
            );

            z += m.w2[j] * h[j];
        }

        double p = sigmoid(z);
        double dz = p - Y[i];

        for (int j = 0; j < H; j++) {

            double oldW2 = m.w2[j];

            g.w2[j] = dz * h[j];

            double dh = dz * oldW2;
            double dzj = dh * h[j] * (1 - h[j]);

            g.w1[j][0] = dzj * X[i][0];
            g.w1[j][1] = dzj * X[i][1];
            g.b1[j] = dzj;
        }

        g.b2 = dz;

        return g;
    }

    static void applySGD(Model m, Grad g) {
        for (int j = 0; j < H; j++) {
            m.w1[j][0] -= LR * g.w1[j][0];
            m.w1[j][1] -= LR * g.w1[j][1];
            m.b1[j] -= LR * g.b1[j];
            m.w2[j] -= LR * g.w2[j];
        }

        m.b2 -= LR * g.b2;
    }

    static void trainBatchGD(Model m) {
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            Grad g = batchGradient(m);
            applySGD(m, g);
        }
    }

    static void trainSGD(Model m) {
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            for (int i = 0; i < X.length; i++) {
                Grad g = sampleGradient(m, i);
                applySGD(m, g);
            }
        }
    }

    static void trainMomentum(Model m) {

        Grad v = new Grad();

        for (int epoch = 0; epoch < EPOCHS; epoch++) {

            Grad g = batchGradient(m);

            for (int j = 0; j < H; j++) {

                v.w1[j][0] =
                    BETA * v.w1[j][0] - LR * g.w1[j][0];

                v.w1[j][1] =
                    BETA * v.w1[j][1] - LR * g.w1[j][1];

                v.b1[j] =
                    BETA * v.b1[j] - LR * g.b1[j];

                v.w2[j] =
                    BETA * v.w2[j] - LR * g.w2[j];

                m.w1[j][0] += v.w1[j][0];
                m.w1[j][1] += v.w1[j][1];
                m.b1[j] += v.b1[j];
                m.w2[j] += v.w2[j];
            }

            v.b2 = BETA * v.b2 - LR * g.b2;
            m.b2 += v.b2;
        }
    }

    static Model lookAhead(Model m, Grad v) {

        Model look = new Model();

        for (int j = 0; j < H; j++) {

            look.w1[j][0] =
                m.w1[j][0] + BETA * v.w1[j][0];

            look.w1[j][1] =
                m.w1[j][1] + BETA * v.w1[j][1];

            look.b1[j] =
                m.b1[j] + BETA * v.b1[j];

            look.w2[j] =
                m.w2[j] + BETA * v.w2[j];
        }

        look.b2 = m.b2 + BETA * v.b2;

        return look;
    }

    static void trainNesterov(Model m) {

        Grad v = new Grad();

        for (int epoch = 0; epoch < EPOCHS; epoch++) {

            // True Nesterov:
            // calculate the gradient at the look-ahead parameters.
            Model look = lookAhead(m, v);
            Grad g = batchGradient(look);

            for (int j = 0; j < H; j++) {

                v.w1[j][0] =
                    BETA * v.w1[j][0] - LR * g.w1[j][0];

                v.w1[j][1] =
                    BETA * v.w1[j][1] - LR * g.w1[j][1];

                v.b1[j] =
                    BETA * v.b1[j] - LR * g.b1[j];

                v.w2[j] =
                    BETA * v.w2[j] - LR * g.w2[j];

                m.w1[j][0] += v.w1[j][0];
                m.w1[j][1] += v.w1[j][1];
                m.b1[j] += v.b1[j];
                m.w2[j] += v.w2[j];
            }

            v.b2 = BETA * v.b2 - LR * g.b2;
            m.b2 += v.b2;
        }
    }

    public static void main(String[] args) {

        String[] names = {
            "Batch GD",
            "SGD",
            "Momentum",
            "Nesterov"
        };

        System.out.println("XOR optimizer comparison");
        System.out.println("--------------------------------");

        for (String name : names) {

            Model model = new Model();
            double initialLoss = loss(model);

            long start = System.nanoTime();

            switch (name) {
                case "Batch GD":
                    trainBatchGD(model);
                    break;

                case "SGD":
                    trainSGD(model);
                    break;

                case "Momentum":
                    trainMomentum(model);
                    break;

                case "Nesterov":
                    trainNesterov(model);
                    break;
            }

            long end = System.nanoTime();

            System.out.printf(
                "%-10s initial=%.10f final=%.10f time=%.2f ms%n",
                name,
                initialLoss,
                loss(model),
                (end - start) / 1_000_000.0
            );
        }
    }
}
