package pbl.quality;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.BoundingBox;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.output.Rectangle;
import ai.djl.repository.zoo.ZooModel;

import pbl.detection.YoloDetector;

public final class ContaminationAnalyzer {

    private static final double CLEAN_THRESHOLD =
        90.0;

    private static final double MINOR_THRESHOLD =
        75.0;


    public enum QualityStatus {

        CLEAN,
        MINOR_CONTAMINATION,
        CONTAMINATED,
        NO_WASTE_DETECTED
    }


    public static final class QualityResult {

        public final String dominantMaterial;

        public final double purityPercent;
        public final double contaminationPercent;

        public final QualityStatus status;

        public final int detectedObjects;

        public final Map<String, Double>
            materialAreaPercent;


        QualityResult(
                String dominantMaterial,
                double purityPercent,
                double contaminationPercent,
                QualityStatus status,
                int detectedObjects,
                Map<String, Double>
                    materialAreaPercent) {

            this.dominantMaterial =
                dominantMaterial;

            this.purityPercent =
                purityPercent;

            this.contaminationPercent =
                contaminationPercent;

            this.status =
                status;

            this.detectedObjects =
                detectedObjects;

            this.materialAreaPercent =
                materialAreaPercent;
        }
    }


    private ContaminationAnalyzer() {
    }


    private static double boxArea(
            BoundingBox box) {

        Rectangle r =
            box.getBounds();

        return Math.max(
            0.0,
            r.getWidth()
        )
        * Math.max(
            0.0,
            r.getHeight()
        );
    }


    public static QualityResult analyze(
            DetectedObjects detections) {

        Map<String, Double> areas =
            new LinkedHashMap<>();


        for (String className :
                YoloDetector.CLASS_NAMES) {

            areas.put(
                className,
                0.0
            );
        }


        List<DetectedObjects.DetectedObject>
            objects =
                detections.items();


        double totalArea = 0.0;


        for (DetectedObjects.DetectedObject object :
                objects) {

            String material =
                object.getClassName();


            if (!areas.containsKey(material)) {
                continue;
            }


            double area =
                boxArea(
                    object.getBoundingBox()
                );


            /*
             * Weight area by detection confidence.
             * Low-confidence objects therefore have
             * less influence on stream purity.
             */
            double weightedArea =
                area
                * object.getProbability();


            areas.put(
                material,
                areas.get(material)
                + weightedArea
            );


            totalArea +=
                weightedArea;
        }


        if (totalArea <= 0.0) {

            return new QualityResult(
                "NONE",
                0.0,
                0.0,
                QualityStatus
                    .NO_WASTE_DETECTED,
                0,
                areas
            );
        }


        String dominant =
            "NONE";

        double dominantArea =
            -1.0;


        Map<String, Double> percentages =
            new LinkedHashMap<>();


        for (String material :
                YoloDetector.CLASS_NAMES) {

            double area =
                areas.get(material);


            double percent =
                100.0
                * area
                / totalArea;


            percentages.put(
                material,
                percent
            );


            if (area > dominantArea) {

                dominantArea =
                    area;

                dominant =
                    material;
            }
        }


        double purity =
            100.0
            * dominantArea
            / totalArea;


        double contamination =
            100.0 - purity;


        QualityStatus status;


        if (purity >= CLEAN_THRESHOLD) {

            status =
                QualityStatus.CLEAN;

        } else if (purity >= MINOR_THRESHOLD) {

            status =
                QualityStatus
                    .MINOR_CONTAMINATION;

        } else {

            status =
                QualityStatus
                    .CONTAMINATED;
        }


        return new QualityResult(
            dominant,
            purity,
            contamination,
            status,
            objects.size(),
            percentages
        );
    }


    private static void printResult(
            QualityResult result) {

        System.out.println();
        System.out.println(
            "===== RECYCLING QUALITY ====="
        );

        System.out.println(
            "Detected objects : "
            + result.detectedObjects
        );

        System.out.println(
            "Dominant material : "
            + result.dominantMaterial
        );


        System.out.printf(
            Locale.US,
            "Purity            : %.2f%%%n",
            result.purityPercent
        );


        System.out.printf(
            Locale.US,
            "Contamination     : %.2f%%%n",
            result.contaminationPercent
        );


        System.out.println(
            "Quality status    : "
            + result.status
        );


        System.out.println();
        System.out.println(
            "Material composition:"
        );


        for (Map.Entry<String, Double> entry :
                result.materialAreaPercent
                    .entrySet()) {

            System.out.printf(
                Locale.US,
                "  %-18s %.2f%%%n",
                entry.getKey(),
                entry.getValue()
            );
        }
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " WASTE CONTAMINATION ANALYZER — JAVA"
        );

        System.out.println(
            "======================================"
        );


        if (args.length == 0) {

            System.out.println(
                "Usage: provide an image path."
            );

            return;
        }


        Path imagePath =
            Paths.get(
                args[0]
            );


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


        try (ZooModel<Image, DetectedObjects> model =
                    YoloDetector
                        .createCriteria()
                        .loadModel();

             Predictor<Image, DetectedObjects> predictor =
                    model.newPredictor()) {


            long start =
                System.nanoTime();


            DetectedObjects detections =
                predictor.predict(
                    image
                );


            double inferenceMs =
                (System.nanoTime()
                 - start)
                / 1_000_000.0;


            System.out.println();
            System.out.println(
                "===== DETECTIONS ====="
            );

            System.out.println(
                detections
            );


            QualityResult result =
                analyze(
                    detections
                );


            printResult(
                result
            );


            System.out.printf(
                Locale.US,
                "%nInference time    : %.2f ms%n",
                inferenceMs
            );


            System.out.println();
            System.out.println(
                "CONTAMINATION ANALYSIS: PASS"
            );
        }
    }
}
