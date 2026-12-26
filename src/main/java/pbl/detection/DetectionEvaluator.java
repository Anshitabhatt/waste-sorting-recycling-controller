package pbl.detection;

import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import javax.imageio.ImageIO;

import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.BoundingBox;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.output.Rectangle;
import ai.djl.repository.zoo.ZooModel;

public final class DetectionEvaluator {

    private static final int FINAL_FOLD = 4;

    private static final double IOU_THRESHOLD = 0.50;

    private static final Path CSV =
        Paths.get(
            "data/model_data/detection/annotations.csv"
        );

    private static final Path IMAGE_ROOT =
        Paths.get(
            "data/prepared/images"
        );

    private static final Path RESULTS =
        Paths.get(
            "results/metrics"
        );

    private static final String[] CLASSES = {
        "PLASTIC",
        "METAL",
        "GLASS",
        "PAPER_CARDBOARD",
        "NON_TARGET"
    };


    private static final class GroundTruth {

        final int classId;

        final double x1;
        final double y1;
        final double x2;
        final double y2;

        boolean matched;

        GroundTruth(
                int classId,
                double x1,
                double y1,
                double x2,
                double y2) {

            this.classId = classId;
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
        }
    }


    private static final class ImageRecord {

        final int imageId;
        final String fileName;

        final List<GroundTruth> objects =
            new ArrayList<>();

        ImageRecord(
                int imageId,
                String fileName) {

            this.imageId = imageId;
            this.fileName = fileName;
        }
    }


    private static final class Prediction {

        final int classId;
        final double confidence;

        final double x1;
        final double y1;
        final double x2;
        final double y2;

        boolean truePositive;

        Prediction(
                int classId,
                double confidence,
                double x1,
                double y1,
                double x2,
                double y2) {

            this.classId = classId;
            this.confidence = confidence;
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
        }
    }


    private static String clean(
            String value) {

        value = value.trim();

        if (value.startsWith("\"")
                && value.endsWith("\"")
                && value.length() >= 2) {

            value =
                value.substring(
                    1,
                    value.length() - 1
                );
        }

        return value.replace(
            "\"\"",
            "\""
        );
    }


    private static int classId(
            String name) {

        for (int i = 0;
             i < CLASSES.length;
             i++) {

            if (CLASSES[i].equals(name)) {
                return i;
            }
        }

        return -1;
    }


    private static Map<Integer, ImageRecord>
            loadFinalFold()
            throws Exception {

        Map<Integer, ImageRecord> images =
            new LinkedHashMap<>();

        try (BufferedReader reader =
                Files.newBufferedReader(CSV)) {

            String header =
                reader.readLine();

            if (header == null) {
                throw new IllegalStateException(
                    "Detection CSV is empty."
                );
            }

            String line;

            while ((line =
                    reader.readLine()) != null) {

                if (line.isBlank()) {
                    continue;
                }

                String[] p =
                    line.split(",", -1);

                if (p.length != 9) {
                    throw new IllegalStateException(
                        "Unexpected detection CSV row."
                    );
                }

                int fold =
                    Integer.parseInt(p[3]);

                if (fold != FINAL_FOLD) {
                    continue;
                }

                int imageId =
                    Integer.parseInt(p[1]);

                String fileName =
                    clean(p[2]);

                String material =
                    clean(p[4]);

                int classId =
                    classId(material);

                if (classId < 0) {
                    throw new IllegalStateException(
                        "Unknown class: " + material
                    );
                }

                double x =
                    Double.parseDouble(p[5]);

                double y =
                    Double.parseDouble(p[6]);

                double width =
                    Double.parseDouble(p[7]);

                double height =
                    Double.parseDouble(p[8]);

                ImageRecord image =
                    images.computeIfAbsent(
                        imageId,
                        id ->
                            new ImageRecord(
                                id,
                                fileName
                            )
                    );

                image.objects.add(
                    new GroundTruth(
                        classId,
                        x,
                        y,
                        x + width,
                        y + height
                    )
                );
            }
        }

        return images;
    }


    private static double iou(
            double ax1,
            double ay1,
            double ax2,
            double ay2,
            double bx1,
            double by1,
            double bx2,
            double by2) {

        double ix1 =
            Math.max(ax1, bx1);

        double iy1 =
            Math.max(ay1, by1);

        double ix2 =
            Math.min(ax2, bx2);

        double iy2 =
            Math.min(ay2, by2);

        double intersectionWidth =
            Math.max(
                0.0,
                ix2 - ix1
            );

        double intersectionHeight =
            Math.max(
                0.0,
                iy2 - iy1
            );

        double intersection =
            intersectionWidth
            * intersectionHeight;

        double areaA =
            Math.max(0.0, ax2 - ax1)
            * Math.max(0.0, ay2 - ay1);

        double areaB =
            Math.max(0.0, bx2 - bx1)
            * Math.max(0.0, by2 - by1);

        double union =
            areaA + areaB - intersection;

        if (union <= 0.0) {
            return 0.0;
        }

        return intersection / union;
    }


    /*
     * Interpolated AP from the precision-recall curve.
     */
    private static double averagePrecision(
            List<Prediction> predictions,
            int groundTruthCount) {

        if (groundTruthCount == 0) {
            return 0.0;
        }

        predictions.sort(
            Comparator.comparingDouble(
                (Prediction p) ->
                    p.confidence
            ).reversed()
        );

        int tp = 0;
        int fp = 0;

        double[] recalls =
            new double[predictions.size()];

        double[] precisions =
            new double[predictions.size()];

        for (int i = 0;
             i < predictions.size();
             i++) {

            if (predictions
                    .get(i)
                    .truePositive) {

                tp++;

            } else {

                fp++;
            }

            recalls[i] =
                tp / (double) groundTruthCount;

            precisions[i] =
                tp / (double) (tp + fp);
        }


        /*
         * Standard 101-point interpolated AP.
         */
        double sum = 0.0;

        for (int r = 0;
             r <= 100;
             r++) {

            double recallLevel =
                r / 100.0;

            double bestPrecision = 0.0;

            for (int i = 0;
                 i < recalls.length;
                 i++) {

                if (recalls[i]
                        >= recallLevel) {

                    bestPrecision =
                        Math.max(
                            bestPrecision,
                            precisions[i]
                        );
                }
            }

            sum += bestPrecision;
        }

        return sum / 101.0;
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " YOLO FINAL DETECTION EVALUATION"
        );

        System.out.println(
            "======================================"
        );

        System.out.println(
            "Model      : frozen waste YOLO"
        );

        System.out.println(
            "Test fold  : 4 FINAL HELD-OUT"
        );

        System.out.println(
            "IoU match  : >= "
            + IOU_THRESHOLD
        );


        Map<Integer, ImageRecord> images =
            loadFinalFold();


        int totalGroundTruth = 0;

        int[] groundTruthPerClass =
            new int[CLASSES.length];

        for (ImageRecord image :
                images.values()) {

            totalGroundTruth +=
                image.objects.size();

            for (GroundTruth gt :
                    image.objects) {

                groundTruthPerClass[
                    gt.classId
                ]++;
            }
        }


        System.out.println(
            "Test images: "
            + images.size()
        );

        System.out.println(
            "Test objects: "
            + totalGroundTruth
        );


        if (images.size() != 300
                || totalGroundTruth != 965) {

            throw new IllegalStateException(
                "Final Fold-4 counts changed."
            );
        }


        @SuppressWarnings("unchecked")
        List<Prediction>[] predictionsByClass =
            new List[CLASSES.length];

        for (int i = 0;
             i < CLASSES.length;
             i++) {

            predictionsByClass[i] =
                new ArrayList<>();
        }


        int[] tp =
            new int[CLASSES.length];

        int[] fp =
            new int[CLASSES.length];


        long totalInferenceNanos = 0L;

        int evaluated = 0;


        try (ZooModel<Image, DetectedObjects> model =
                    YoloDetector
                        .createCriteria()
                        .loadModel();

             Predictor<Image, DetectedObjects> predictor =
                    model.newPredictor()) {


            for (ImageRecord record :
                    images.values()) {

                Path imagePath =
                    IMAGE_ROOT.resolve(
                        record.fileName
                    );

                BufferedImage buffered =
                    ImageIO.read(
                        imagePath.toFile()
                    );

                if (buffered == null) {

                    throw new IllegalStateException(
                        "Unreadable image: "
                        + imagePath
                    );
                }


                double imageWidth =
                    buffered.getWidth();

                double imageHeight =
                    buffered.getHeight();


                /*
                 * Reset GT matching for this image.
                 */
                for (GroundTruth gt :
                        record.objects) {

                    gt.matched = false;
                }


                Image image =
                    ImageFactory
                        .getInstance()
                        .fromFile(imagePath);


                long start =
                    System.nanoTime();

                DetectedObjects result =
                    predictor.predict(image);

                totalInferenceNanos +=
                    System.nanoTime() - start;


                List<DetectedObjects.DetectedObject>
                    detections =
                        new ArrayList<>(
                            result.items()
                        );


                /*
                 * Highest-confidence predictions
                 * get first opportunity to match GT.
                 */
                detections.sort(
                    Comparator.comparingDouble(
                        (DetectedObjects.DetectedObject d) ->
                            d.getProbability()
                    ).reversed()
                );


                for (DetectedObjects.DetectedObject detection :
                        detections) {

                    int predictedClass =
                        classId(
                            detection.getClassName()
                        );

                    if (predictedClass < 0) {
                        continue;
                    }


                    BoundingBox box =
                        detection
                            .getBoundingBox();

                    Rectangle bounds =
                        box.getBounds();


                    /*
                     * DJL may return either normalized
                     * coordinates or pixel coordinates
                     * depending on translator settings.
                     */
                    double px1;
                    double py1;
                    double px2;
                    double py2;


                    if (bounds.getX() <= 1.0
                            && bounds.getY() <= 1.0
                            && bounds.getWidth() <= 1.0
                            && bounds.getHeight() <= 1.0) {

                        px1 =
                            bounds.getX()
                            * imageWidth;

                        py1 =
                            bounds.getY()
                            * imageHeight;

                        px2 =
                            (bounds.getX()
                             + bounds.getWidth())
                            * imageWidth;

                        py2 =
                            (bounds.getY()
                             + bounds.getHeight())
                            * imageHeight;

                    } else {

                        /*
                         * Translator operated on 640x640.
                         * Scale prediction back to the
                         * original image dimensions.
                         */
                        px1 =
                            bounds.getX()
                            * imageWidth
                            / YoloDetector.INPUT_SIZE;

                        py1 =
                            bounds.getY()
                            * imageHeight
                            / YoloDetector.INPUT_SIZE;

                        px2 =
                            (bounds.getX()
                             + bounds.getWidth())
                            * imageWidth
                            / YoloDetector.INPUT_SIZE;

                        py2 =
                            (bounds.getY()
                             + bounds.getHeight())
                            * imageHeight
                            / YoloDetector.INPUT_SIZE;
                    }


                    Prediction prediction =
                        new Prediction(
                            predictedClass,
                            detection
                                .getProbability(),
                            px1,
                            py1,
                            px2,
                            py2
                        );


                    GroundTruth bestMatch = null;

                    double bestIou = 0.0;


                    for (GroundTruth gt :
                            record.objects) {

                        if (gt.matched
                                || gt.classId
                                    != predictedClass) {

                            continue;
                        }


                        double currentIou =
                            iou(
                                prediction.x1,
                                prediction.y1,
                                prediction.x2,
                                prediction.y2,
                                gt.x1,
                                gt.y1,
                                gt.x2,
                                gt.y2
                            );


                        if (currentIou
                                > bestIou) {

                            bestIou =
                                currentIou;

                            bestMatch =
                                gt;
                        }
                    }


                    if (bestMatch != null
                            && bestIou
                                >= IOU_THRESHOLD) {

                        bestMatch.matched =
                            true;

                        prediction.truePositive =
                            true;

                        tp[predictedClass]++;

                    } else {

                        fp[predictedClass]++;
                    }


                    predictionsByClass[
                        predictedClass
                    ].add(prediction);
                }


                evaluated++;

                if (evaluated % 25 == 0
                        || evaluated
                            == images.size()) {

                    System.out.println(
                        "Evaluated "
                        + evaluated
                        + " / "
                        + images.size()
                    );
                }
            }
        }


        int[] fn =
            new int[CLASSES.length];

        double[] ap =
            new double[CLASSES.length];


        double map = 0.0;


        System.out.println();
        System.out.println(
            "===== FINAL FOLD-4 RESULTS ====="
        );

        System.out.printf(
            "%-18s %7s %7s %7s %10s %10s %10s %10s%n",
            "Class",
            "TP",
            "FP",
            "FN",
            "Precision",
            "Recall",
            "F1",
            "AP@0.50"
        );


        for (int c = 0;
             c < CLASSES.length;
             c++) {

            fn[c] =
                groundTruthPerClass[c]
                - tp[c];


            double precision =
                tp[c] + fp[c] == 0
                ? 0.0
                : tp[c]
                  / (double)
                    (tp[c] + fp[c]);


            double recall =
                groundTruthPerClass[c] == 0
                ? 0.0
                : tp[c]
                  / (double)
                    groundTruthPerClass[c];


            double f1 =
                precision + recall == 0.0
                ? 0.0
                : 2.0
                  * precision
                  * recall
                  / (precision + recall);


            ap[c] =
                averagePrecision(
                    predictionsByClass[c],
                    groundTruthPerClass[c]
                );


            map += ap[c];


            System.out.printf(
                Locale.US,
                "%-18s %7d %7d %7d %10.4f %10.4f %10.4f %10.4f%n",
                CLASSES[c],
                tp[c],
                fp[c],
                fn[c],
                precision,
                recall,
                f1,
                ap[c]
            );
        }


        map /= CLASSES.length;


        double averageMs =
            totalInferenceNanos
            / 1_000_000.0
            / images.size();


        double fps =
            averageMs <= 0.0
            ? 0.0
            : 1000.0 / averageMs;


        System.out.println();

        System.out.printf(
            Locale.US,
            "mAP@0.50            : %.4f%n",
            map
        );

        System.out.printf(
            Locale.US,
            "Average inference   : %.2f ms/image%n",
            averageMs
        );

        System.out.printf(
            Locale.US,
            "Approx Java FPS     : %.2f%n",
            fps
        );


        Files.createDirectories(
            RESULTS
        );


        StringBuilder csv =
            new StringBuilder();

        csv.append(
            "class,tp,fp,fn,ap50\n"
        );


        for (int c = 0;
             c < CLASSES.length;
             c++) {

            csv.append(
                String.format(
                    Locale.US,
                    "%s,%d,%d,%d,%.6f%n",
                    CLASSES[c],
                    tp[c],
                    fp[c],
                    fn[c],
                    ap[c]
                )
            );
        }


        csv.append(
            String.format(
                Locale.US,
                "mAP50,,,,%.6f%n",
                map
            )
        );


        Files.writeString(
            RESULTS.resolve(
                "yolo_final_fold4.csv"
            ),
            csv.toString()
        );


        System.out.println(
            "Results saved: "
            + RESULTS.resolve(
                "yolo_final_fold4.csv"
            )
        );

        System.out.println();
        System.out.println(
            "Fold 4 used exactly for final "
            + "frozen YOLO evaluation."
        );

        System.out.println(
            "YOLO FINAL EVALUATION: PASS"
        );
    }
}
