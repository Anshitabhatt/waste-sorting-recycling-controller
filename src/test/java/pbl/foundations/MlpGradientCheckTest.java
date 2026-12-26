package pbl.foundations;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

class MlpGradientCheckTest {

    @Test
    void backpropMatchesNumericalGradient() {

        Random random = new Random(42);

        double[] parameters =
                new double[MlpGradientCheck.N];

        for (int i = 0; i < parameters.length; i++) {
            parameters[i] =
                    random.nextGaussian();
        }

        double error =
                MlpGradientCheck
                    .maxRelativeError(parameters);

        assertTrue(
            error < 1e-6,
            "Maximum relative error was " + error
        );
    }

    @Test
    void sigmoidAtZeroIsHalf() {

        double output =
                MlpGradientCheck.sigmoid(0.0);

        assertTrue(
            Math.abs(output - 0.5) < 1e-12
        );
    }
}
