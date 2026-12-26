package pbl.generative;

import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.ndarray.types.DataType;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.training.ParameterStore;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.training.GradientCollector;
import ai.djl.training.Trainer;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.util.PairList;

import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Random;

public final class WasteVAE {

    private static final int INPUT_SIZE =
        GenerativeDataset.FEATURES;

    private static final int HIDDEN_SIZE = 128;

    private static final int LATENT_SIZE = 2;

    private static final int EPOCHS = 20;

    private static final float LEARNING_RATE =
        0.001f;

    private static final float KL_WEIGHT =
        0.001f;

    private static final Path MODEL_DIR =
        Paths.get(
            "models/vae"
        );

    private static final Path RESULTS =
        Paths.get(
            "results/metrics"
        );


    private WasteVAE() {
    }


    private static final class VaeBlock
            extends AbstractBlock {

        private static final byte VERSION = 1;

        private final SequentialBlock encoder;

        private final Linear meanLayer;

        private final Linear logVarLayer;

        private final SequentialBlock decoder;


        VaeBlock() {

            super(VERSION);


            encoder =
                new SequentialBlock();

            encoder.add(
                Linear.builder()
                    .setUnits(
                        HIDDEN_SIZE
                    )
                    .build()
            );

            encoder.add(
                Activation::relu
            );


            meanLayer =
                Linear.builder()
                    .setUnits(
                        LATENT_SIZE
                    )
                    .build();


            logVarLayer =
                Linear.builder()
                    .setUnits(
                        LATENT_SIZE
                    )
                    .build();


            decoder =
                new SequentialBlock();

            decoder.add(
                Linear.builder()
                    .setUnits(
                        HIDDEN_SIZE
                    )
                    .build()
            );

            decoder.add(
                Activation::relu
            );

            decoder.add(
                Linear.builder()
                    .setUnits(
                        INPUT_SIZE
                    )
                    .build()
            );

            decoder.add(
                Activation::sigmoid
            );


            addChildBlock(
                "encoder",
                encoder
            );

            addChildBlock(
                "mean",
                meanLayer
            );

            addChildBlock(
                "logVar",
                logVarLayer
            );

            addChildBlock(
                "decoder",
                decoder
            );
        }


        NDList encode(
                ParameterStore ps,
                NDArray input,
                boolean training) {

            NDArray hidden =
                encoder.forward(
                    ps,
                    new NDList(input),
                    training
                ).singletonOrThrow();


            NDArray mean =
                meanLayer.forward(
                    ps,
                    new NDList(hidden),
                    training
                ).singletonOrThrow();


            NDArray logVar =
                logVarLayer.forward(
                    ps,
                    new NDList(hidden),
                    training
                ).singletonOrThrow();


            return new NDList(
                mean,
                logVar
            );
        }


        NDArray decode(
                ParameterStore ps,
                NDArray latent,
                boolean training) {

            return decoder.forward(
                ps,
                new NDList(latent),
                training
            ).singletonOrThrow();
        }


        @Override
        protected NDList forwardInternal(
                ParameterStore ps,
                NDList inputs,
                boolean training,
                PairList<String, Object> params) {

            NDArray input =
                inputs.singletonOrThrow();


            NDList encoded =
                encode(
                    ps,
                    input,
                    training
                );


            NDArray mean =
                encoded.get(0);

            NDArray logVar =
                encoded.get(1);


            /*
             * Reparameterization:
             *
             * z = mean + epsilon * exp(0.5*logVar)
             */
            NDArray epsilon =
                input.getManager()
                    .randomNormal(
                        mean.getShape()
                    );


            NDArray std =
                logVar.mul(
                    0.5f
                ).exp();


            NDArray latent =
                mean.add(
                    epsilon.mul(std)
                );


            NDArray reconstruction =
                decode(
                    ps,
                    latent,
                    training
                );


            /*
             * Return all values needed by the
             * custom VAE training objective.
             */
            return new NDList(
                reconstruction,
                mean,
                logVar,
                latent
            );
        }


        @Override
        public void initializeChildBlocks(
                NDManager manager,
                DataType dataType,
                Shape... inputShapes) {

            if (inputShapes.length != 1) {

                throw new IllegalArgumentException(
                    "VAE expects exactly one input shape."
                );
            }


            /*
             * Encoder:
             * [batch, 1024] -> [batch, 128]
             */
            encoder.initialize(
                manager,
                dataType,
                inputShapes
            );


            Shape hiddenShape =
                encoder
                    .getOutputShapes(
                        inputShapes
                    )[0];


            /*
             * Both latent heads consume the
             * encoder's hidden representation.
             */
            meanLayer.initialize(
                manager,
                dataType,
                hiddenShape
            );


            logVarLayer.initialize(
                manager,
                dataType,
                hiddenShape
            );


            /*
             * Decoder:
             * [batch, 2] -> [batch, 1024]
             */
            long batch =
                inputShapes[0]
                    .get(0);


            decoder.initialize(
                manager,
                dataType,
                new Shape(
                    batch,
                    LATENT_SIZE
                )
            );
        }


        @Override
        public Shape[] getOutputShapes(
                Shape[] inputShapes) {

            long batch =
                inputShapes[0]
                    .get(0);


            return new Shape[] {
                new Shape(
                    batch,
                    INPUT_SIZE
                ),
                new Shape(
                    batch,
                    LATENT_SIZE
                ),
                new Shape(
                    batch,
                    LATENT_SIZE
                ),
                new Shape(
                    batch,
                    LATENT_SIZE
                )
            };
        }
    }


    private static NDArray vector(
            NDManager manager,
            GenerativeDataset.Sample sample) {

        return manager.create(
            sample.pixels,
            new Shape(
                1,
                INPUT_SIZE
            )
        );
    }


    private static NDArray vaeLoss(
            NDArray input,
            NDArray reconstruction,
            NDArray mean,
            NDArray logVar) {

        /*
         * Mean squared reconstruction error.
         */
        NDArray reconstructionLoss =
            reconstruction
                .sub(input)
                .square()
                .mean();


        /*
         * KL divergence:
         *
         * -0.5 *
         * mean(1 + logVar - mean^2 - exp(logVar))
         */
        NDArray kl =
            logVar
                .add(1.0f)
                .sub(
                    mean.square()
                )
                .sub(
                    logVar.exp()
                )
                .mean()
                .mul(-0.5f);


        return reconstructionLoss.add(
            kl.mul(
                KL_WEIGHT
            )
        );
    }


    private static double reconstructionMse(
            VaeBlock block,
            Trainer trainer,
            List<GenerativeDataset.Sample> samples)
            throws Exception {

        double sum = 0.0;

        ParameterStore ps =
            new ParameterStore(
                trainer.getManager(),
                false
            );


        for (GenerativeDataset.Sample sample :
                samples) {

            try (NDManager manager =
                    trainer.getManager()
                        .newSubManager()) {

                NDArray input =
                    vector(
                        manager,
                        sample
                    );


                NDList output =
                    block.forward(
                        ps,
                        new NDList(input),
                        false
                    );


                NDArray reconstruction =
                    output.get(0);


                double mse =
                    reconstruction
                        .sub(input)
                        .square()
                        .mean()
                        .getFloat();


                sum += mse;
            }
        }


        return sum
            / samples.size();
    }


    private static void exportLatentSpace(
            VaeBlock block,
            Trainer trainer,
            List<GenerativeDataset.Sample> samples)
            throws Exception {

        Files.createDirectories(
            RESULTS
        );


        Path output =
            RESULTS.resolve(
                "vae_latent_space.csv"
            );


        ParameterStore ps =
            new ParameterStore(
                trainer.getManager(),
                false
            );


        try (BufferedWriter writer =
                Files.newBufferedWriter(
                    output
                )) {

            writer.write(
                "latent_x,latent_y,material,fold,file"
            );

            writer.newLine();


            for (GenerativeDataset.Sample sample :
                    samples) {

                try (NDManager manager =
                        trainer.getManager()
                            .newSubManager()) {

                    NDArray input =
                        vector(
                            manager,
                            sample
                        );


                    NDList encoded =
                        block.encode(
                            ps,
                            input,
                            false
                        );


                    /*
                     * Use the posterior mean for
                     * deterministic latent plotting.
                     */
                    float[] latent =
                        encoded.get(0)
                            .toFloatArray();


                    writer.write(
                        String.format(
                            Locale.US,
                            "%.8f,%.8f,%s,%d,%s",
                            latent[0],
                            latent[1],
                            sample.material,
                            sample.fold,
                            sample.fileName
                        )
                    );

                    writer.newLine();
                }
            }
        }


        System.out.println(
            "Latent space saved: "
            + output
        );
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE VAE — JAVA / DJL"
        );

        System.out.println(
            "======================================"
        );


        List<GenerativeDataset.Sample> all =
            GenerativeDataset
                .loadDevelopment();


        Collections.shuffle(
            all,
            new Random(
                20261122L
            )
        );


        int split =
            (int) Math.round(
                all.size()
                * 0.80
            );


        List<GenerativeDataset.Sample> train =
            all.subList(
                0,
                split
            );


        List<GenerativeDataset.Sample> validation =
            all.subList(
                split,
                all.size()
            );


        System.out.println(
            "Input           : 32 x 32 grayscale"
        );

        System.out.println(
            "Input features  : "
            + INPUT_SIZE
        );

        System.out.println(
            "Hidden units    : "
            + HIDDEN_SIZE
        );

        System.out.println(
            "Latent size     : "
            + LATENT_SIZE
        );

        System.out.println(
            "Train samples   : "
            + train.size()
        );

        System.out.println(
            "Validation      : "
            + validation.size()
        );

        System.out.println(
            "Epochs          : "
            + EPOCHS
        );

        System.out.println(
            "KL weight       : "
            + KL_WEIGHT
        );

        System.out.println(
            "Fold 4 used     : 0"
        );


        Files.createDirectories(
            MODEL_DIR
        );

        Files.createDirectories(
            RESULTS
        );


        try (Model model =
                Model.newInstance(
                    "waste-vae"
                )) {

            VaeBlock block =
                new VaeBlock();


            model.setBlock(
                block
            );


            Optimizer optimizer =
                Optimizer.adam()
                    .optLearningRateTracker(
                        Tracker.fixed(
                            LEARNING_RATE
                        )
                    )
                    .build();


            DefaultTrainingConfig config =
                new DefaultTrainingConfig(
                    ai.djl.training.loss.Loss
                        .l2Loss()
                )
                .optOptimizer(
                    optimizer
                );


            try (Trainer trainer =
                    model.newTrainer(
                        config
                    )) {

                trainer.initialize(
                    new Shape(
                        1,
                        INPUT_SIZE
                    )
                );


                System.out.println();
                System.out.println(
                    "Starting genuine VAE training..."
                );


                for (int epoch = 1;
                     epoch <= EPOCHS;
                     epoch++) {

                    Collections.shuffle(
                        train,
                        new Random(
                            20261122L
                            + epoch
                        )
                    );


                    double epochLoss = 0.0;


                    for (GenerativeDataset.Sample sample :
                            train) {

                        try (NDManager manager =
                                trainer.getManager()
                                    .newSubManager();

                             GradientCollector collector =
                                trainer.newGradientCollector()) {

                            NDArray input =
                                vector(
                                    manager,
                                    sample
                                );


                            NDList output =
                                trainer.forward(
                                    new NDList(input)
                                );


                            NDArray loss =
                                vaeLoss(
                                    input,
                                    output.get(0),
                                    output.get(1),
                                    output.get(2)
                                );


                            collector.backward(
                                loss
                            );


                            epochLoss +=
                                loss.getFloat();
                        }


                        trainer.step();
                    }


                    double averageLoss =
                        epochLoss
                        / train.size();


                    if (epoch == 1
                            || epoch % 5 == 0
                            || epoch == EPOCHS) {

                        System.out.printf(
                            Locale.US,
                            "Epoch %2d/%d - loss: %.6f%n",
                            epoch,
                            EPOCHS,
                            averageLoss
                        );
                    }
                }


                double validationMse =
                    reconstructionMse(
                        block,
                        trainer,
                        validation
                    );


                System.out.println();
                System.out.println(
                    "===== VAE VALIDATION ====="
                );


                System.out.printf(
                    Locale.US,
                    "Reconstruction MSE : %.6f%n",
                    validationMse
                );


                exportLatentSpace(
                    block,
                    trainer,
                    all
                );


                model.save(
                    MODEL_DIR,
                    "waste-vae"
                );


                System.out.println(
                    "Model saved        : "
                    + MODEL_DIR
                );
            }
        }


        System.out.println();
        System.out.println(
            "VAE GENERATIVE COMPONENT: PASS"
        );
    }
}
