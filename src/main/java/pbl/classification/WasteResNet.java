package pbl.classification;

import ai.djl.basicmodelzoo.cv.classification.ResNetV1;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;

public class WasteResNet {

    public static final int IMAGE_SIZE = 128;
    public static final int NUM_CLASSES = 5;

    public static Block createNetwork() {

        return ResNetV1.builder()
            .setNumLayers(18)
            .setOutSize(NUM_CLASSES)
            .setImageShape(
                new Shape(
                    3,
                    IMAGE_SIZE,
                    IMAGE_SIZE
                )
            )
            .build();
    }


    public static void main(String[] args) {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE RESNET18 — JAVA / DJL"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Architecture : ResNet-18"
        );

        System.out.println(
            "Input        : 128 x 128 RGB"
        );

        System.out.println(
            "Classes      : 5"
        );

        System.out.println(
            "Train        : folds 0, 1, 2"
        );

        System.out.println(
            "Validation   : fold 3"
        );

        System.out.println(
            "Final test   : fold 4 LOCKED"
        );

        System.out.println();

        System.out.println(
            "Residual learning:"
        );

        System.out.println(
            "output = F(x) + x"
        );

        Block network =
            createNetwork();

        if (network == null) {
            throw new IllegalStateException(
                "ResNet18 creation failed."
            );
        }

        System.out.println();
        System.out.println(
            "RESNET18 ARCHITECTURE CHECK: PASS"
        );
    }
}
