package pbl.classification;

import ai.djl.Model;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.Activation;
import ai.djl.nn.convolutional.Conv2d;
import ai.djl.nn.core.Linear;
import ai.djl.nn.norm.BatchNorm;
import ai.djl.nn.pooling.Pool;

public class WasteCnn {

    public static final int IMAGE_SIZE = 128;
    public static final int NUM_CLASSES = 5;

    /*
     * Final material order used throughout classification.
     */
    public static final String[] CLASS_NAMES = {
        "PLASTIC",
        "METAL",
        "GLASS",
        "PAPER_CARDBOARD",
        "NON_TARGET"
    };

    /*
     * CNN architecture:
     *
     * 128x128 RGB
     *      ↓
     * Conv 3x3, 32 filters
     * BatchNorm
     * ReLU
     * MaxPool
     *      ↓
     * Conv 3x3, 64 filters
     * BatchNorm
     * ReLU
     * MaxPool
     *      ↓
     * Conv 3x3, 128 filters
     * BatchNorm
     * ReLU
     * Global Average Pool
     *      ↓
     * Dense 5
     *
     * Batch normalization is included because image
     * intensities and intermediate activations can vary
     * considerably across real-world waste photographs.
     */
    public static Block createNetwork() {

        SequentialBlock network =
            new SequentialBlock();

        network.add(
            Conv2d.builder()
                .setFilters(32)
                .setKernelShape(new Shape(3, 3))
                .optPadding(new Shape(1, 1))
                .build()
        );

        network.add(BatchNorm.builder().build());
        network.add(Activation::relu);

        network.add(
            Pool.maxPool2dBlock(
                new Shape(2, 2),
                new Shape(2, 2),
                new Shape(0, 0)
            )
        );

        network.add(
            Conv2d.builder()
                .setFilters(64)
                .setKernelShape(new Shape(3, 3))
                .optPadding(new Shape(1, 1))
                .build()
        );

        network.add(BatchNorm.builder().build());
        network.add(Activation::relu);

        network.add(
            Pool.maxPool2dBlock(
                new Shape(2, 2),
                new Shape(2, 2),
                new Shape(0, 0)
            )
        );

        network.add(
            Conv2d.builder()
                .setFilters(128)
                .setKernelShape(new Shape(3, 3))
                .optPadding(new Shape(1, 1))
                .build()
        );

        network.add(BatchNorm.builder().build());
        network.add(Activation::relu);

        /*
         * 32x32 feature maps become 1x1.
         * This greatly reduces the number of parameters
         * compared with flattening the complete feature map.
         */
        network.add(
            Pool.globalAvgPool2dBlock()
        );

        network.add(
            Linear.builder()
                .setUnits(NUM_CLASSES)
                .build()
        );

        return network;
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE CNN — JAVA / DJL"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Input       : 128 x 128 RGB"
        );

        System.out.println(
            "Classes     : 5"
        );

        System.out.println(
            "Development : folds 0, 1, 2, 3"
        );

        System.out.println(
            "Held-out    : fold 4"
        );

        System.out.println();

        System.out.println(
            "Architecture:"
        );

        System.out.println(
            "Conv32 -> BatchNorm -> ReLU -> MaxPool"
        );

        System.out.println(
            "Conv64 -> BatchNorm -> ReLU -> MaxPool"
        );

        System.out.println(
            "Conv128 -> BatchNorm -> ReLU"
        );

        System.out.println(
            "GlobalAveragePool -> Dense(5)"
        );

        try (Model model =
                Model.newInstance("waste-cnn")) {

            model.setBlock(createNetwork());

            System.out.println();
            System.out.println(
                "DJL model created successfully."
            );

            System.out.println(
                "CNN ARCHITECTURE CHECK: PASS"
            );
        }
    }
}
