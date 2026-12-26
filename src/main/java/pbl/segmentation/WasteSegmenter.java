package pbl.segmentation;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.List;

import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.transform.Resize;
import ai.djl.modality.cv.transform.ToTensor;
import ai.djl.modality.cv.translator.YoloSegmentationTranslator;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.Translator;

public final class WasteSegmenter {

    public static final int INPUT_SIZE = 640;

    public static final List<String> CLASS_NAMES =
        Arrays.asList(
            "PLASTIC",
            "METAL",
            "GLASS",
            "PAPER_CARDBOARD",
            "NON_TARGET"
        );

    private static final Path MODEL_FILE =
        Paths.get(
            "models/segmentation/waste-seg.torchscript"
        );


    private WasteSegmenter() {
    }


    public static Translator<Image, DetectedObjects>
            createTranslator() {

        return YoloSegmentationTranslator
            .builder()
            .setImageSize(
                INPUT_SIZE,
                INPUT_SIZE
            )
            .addTransform(
                new Resize(
                    INPUT_SIZE,
                    INPUT_SIZE
                )
            )
            .addTransform(
                new ToTensor()
            )
            .optSynset(
                CLASS_NAMES
            )
            .optThreshold(
                0.25f
            )
            .optNmsThreshold(
                0.45f
            )
            .build();
    }


    public static Criteria<Image, DetectedObjects>
            createCriteria() {

        return Criteria.builder()
            .setTypes(
                Image.class,
                DetectedObjects.class
            )
            .optModelPath(
                MODEL_FILE
            )
            .optEngine(
                "PyTorch"
            )
            .optTranslator(
                createTranslator()
            )
            .build();
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE SEGMENTATION — JAVA / DJL"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Architecture : YOLO11n-seg"
        );

        System.out.println(
            "Input        : 640 x 640 RGB"
        );

        System.out.println(
            "Classes      : "
            + CLASS_NAMES.size()
        );

        System.out.println(
            "Materials    : "
            + CLASS_NAMES
        );

        System.out.println(
            "Engine       : PyTorch / DJL"
        );


        if (!Files.exists(MODEL_FILE)) {

            throw new IllegalStateException(
                "Segmentation model missing: "
                + MODEL_FILE
            );
        }


        System.out.println(
            "Model        : "
            + MODEL_FILE
        );


        try (ZooModel<Image, DetectedObjects> model =
                    createCriteria().loadModel()) {

            System.out.println();
            System.out.println(
                "Segmentation model loaded."
            );


            if (args.length == 0) {

                System.out.println(
                    "SEGMENTATION MODEL LOAD: PASS"
                );

                return;
            }


            Path imagePath =
                Paths.get(args[0]);


            if (!Files.exists(imagePath)) {

                throw new IllegalArgumentException(
                    "Image missing: "
                    + imagePath
                );
            }


            Image image =
                ImageFactory
                    .getInstance()
                    .fromFile(imagePath);


            try (Predictor<Image, DetectedObjects> predictor =
                    model.newPredictor()) {

                long start =
                    System.nanoTime();

                DetectedObjects result =
                    predictor.predict(image);

                long elapsed =
                    System.nanoTime()
                    - start;


                double ms =
                    elapsed / 1_000_000.0;


                System.out.println();
                System.out.println(
                    "===== SEGMENTATION RESULTS ====="
                );

                System.out.println(
                    result
                );


                System.out.println();
                System.out.println(
                    "Instances detected : "
                    + result.getNumberOfObjects()
                );


                System.out.printf(
                    "Inference time     : %.2f ms%n",
                    ms
                );


                if (ms > 0.0) {

                    System.out.printf(
                        "Approx FPS         : %.2f%n",
                        1000.0 / ms
                    );
                }


                System.out.println();
                System.out.println(
                    "SEGMENTATION INFERENCE: PASS"
                );
            }
        }
    }
}
