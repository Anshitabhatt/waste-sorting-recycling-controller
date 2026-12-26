package pbl.detection;

import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;

import javax.imageio.ImageIO;

public final class YoloDatasetExporter {

    private static final Path CSV =
        Paths.get(
            "data/model_data/detection/annotations.csv"
        );

    private static final Path IMAGE_ROOT =
        Paths.get(
            "data/prepared/images"
        );

    private static final Path OUTPUT =
        Paths.get(
            "data/yolo-waste"
        );

    private static final String[] CLASSES = {
        "PLASTIC",
        "METAL",
        "GLASS",
        "PAPER_CARDBOARD",
        "NON_TARGET"
    };


    private static final class ImageEntry {

        final int imageId;
        final String fileName;
        final int fold;

        final StringBuilder labels =
            new StringBuilder();

        int objectCount;

        ImageEntry(
                int imageId,
                String fileName,
                int fold) {

            this.imageId = imageId;
            this.fileName = fileName;
            this.fold = fold;
        }
    }


    private YoloDatasetExporter() {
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
            String material) {

        for (int i = 0;
             i < CLASSES.length;
             i++) {

            if (CLASSES[i].equals(material)) {
                return i;
            }
        }

        throw new IllegalArgumentException(
            "Unknown material: " + material
        );
    }


    private static String labelFileName(
            String imageFileName) {

        String name =
            Paths.get(imageFileName)
                .getFileName()
                .toString();

        int dot =
            name.lastIndexOf('.');

        if (dot > 0) {
            name = name.substring(0, dot);
        }

        return name + ".txt";
    }


    private static String uniqueImageName(
            ImageEntry image) {

        String original =
            Paths.get(image.fileName)
                .getFileName()
                .toString();

        return String.format(
            "%06d_%s",
            image.imageId,
            original
        );
    }


    private static String uniqueLabelName(
            ImageEntry image) {

        return labelFileName(
            uniqueImageName(image)
        );
    }


    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "======================================"
        );

        System.out.println(
            " YOLO WASTE DATASET EXPORT — JAVA"
        );

        System.out.println(
            "======================================"
        );

        Map<Integer, ImageEntry> images =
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

                int imageId =
                    Integer.parseInt(p[1]);

                String fileName =
                    clean(p[2]);

                int fold =
                    Integer.parseInt(p[3]);

                /*
                 * Fold 4 must never enter the
                 * development YOLO dataset.
                 */
                if (fold == 4) {
                    continue;
                }

                if (fold < 0 || fold > 3) {

                    throw new IllegalStateException(
                        "Unexpected fold: " + fold
                    );
                }

                String material =
                    clean(p[4]);

                double x =
                    Double.parseDouble(p[5]);

                double y =
                    Double.parseDouble(p[6]);

                double width =
                    Double.parseDouble(p[7]);

                double height =
                    Double.parseDouble(p[8]);


                ImageEntry image =
                    images.computeIfAbsent(
                        imageId,
                        id ->
                            new ImageEntry(
                                id,
                                fileName,
                                fold
                            )
                    );


                Path source =
                    IMAGE_ROOT.resolve(
                        fileName
                    );

                BufferedImage buffered =
                    ImageIO.read(
                        source.toFile()
                    );

                if (buffered == null) {

                    throw new IllegalStateException(
                        "Unreadable image: "
                        + source
                    );
                }


                double imageWidth =
                    buffered.getWidth();

                double imageHeight =
                    buffered.getHeight();


                /*
                 * YOLO format:
                 *
                 * class cx cy width height
                 *
                 * All coordinates normalized to [0,1].
                 */
                double centerX =
                    (x + width / 2.0)
                    / imageWidth;

                double centerY =
                    (y + height / 2.0)
                    / imageHeight;

                double normalizedWidth =
                    width / imageWidth;

                double normalizedHeight =
                    height / imageHeight;


                if (centerX < 0.0
                        || centerX > 1.0
                        || centerY < 0.0
                        || centerY > 1.0
                        || normalizedWidth <= 0.0
                        || normalizedWidth > 1.0
                        || normalizedHeight <= 0.0
                        || normalizedHeight > 1.0) {

                    throw new IllegalStateException(
                        "Invalid normalized box for image "
                        + imageId
                    );
                }


                image.labels.append(
                    String.format(
                        java.util.Locale.US,
                        "%d %.8f %.8f %.8f %.8f%n",
                        classId(material),
                        centerX,
                        centerY,
                        normalizedWidth,
                        normalizedHeight
                    )
                );

                image.objectCount++;
            }
        }


        Path trainImages =
            OUTPUT.resolve(
                "images/train"
            );

        Path valImages =
            OUTPUT.resolve(
                "images/val"
            );

        Path trainLabels =
            OUTPUT.resolve(
                "labels/train"
            );

        Path valLabels =
            OUTPUT.resolve(
                "labels/val"
            );


        Files.createDirectories(trainImages);
        Files.createDirectories(valImages);
        Files.createDirectories(trainLabels);
        Files.createDirectories(valLabels);


        int trainingImageCount = 0;
        int validationImageCount = 0;

        int trainingObjectCount = 0;
        int validationObjectCount = 0;


        for (ImageEntry image :
                images.values()) {

            Path source =
                IMAGE_ROOT.resolve(
                    image.fileName
                );

            Path destinationImages;
            Path destinationLabels;


            if (image.fold <= 2) {

                destinationImages =
                    trainImages;

                destinationLabels =
                    trainLabels;

                trainingImageCount++;
                trainingObjectCount +=
                    image.objectCount;

            } else if (image.fold == 3) {

                destinationImages =
                    valImages;

                destinationLabels =
                    valLabels;

                validationImageCount++;
                validationObjectCount +=
                    image.objectCount;

            } else {

                throw new IllegalStateException(
                    "Fold 4 entered exporter."
                );
            }


            Files.copy(
                source,
                destinationImages.resolve(
                    uniqueImageName(image)
                ),
                StandardCopyOption
                    .REPLACE_EXISTING
            );


            Files.writeString(
                destinationLabels.resolve(
                    uniqueLabelName(image)
                ),
                image.labels.toString()
            );
        }


        String yaml =
            "path: "
            + OUTPUT.toAbsolutePath()
            + System.lineSeparator()
            + "train: images/train"
            + System.lineSeparator()
            + "val: images/val"
            + System.lineSeparator()
            + System.lineSeparator()
            + "names:"
            + System.lineSeparator()
            + "  0: PLASTIC"
            + System.lineSeparator()
            + "  1: METAL"
            + System.lineSeparator()
            + "  2: GLASS"
            + System.lineSeparator()
            + "  3: PAPER_CARDBOARD"
            + System.lineSeparator()
            + "  4: NON_TARGET"
            + System.lineSeparator();


        Files.writeString(
            OUTPUT.resolve(
                "dataset.yaml"
            ),
            yaml
        );


        System.out.println(
            "Training images   : "
            + trainingImageCount
        );

        System.out.println(
            "Training objects  : "
            + trainingObjectCount
        );

        System.out.println(
            "Validation images : "
            + validationImageCount
        );

        System.out.println(
            "Validation objects: "
            + validationObjectCount
        );

        System.out.println(
            "Fold-4 exported   : 0"
        );


        if (trainingImageCount != 900
                || trainingObjectCount != 2880
                || validationImageCount != 300
                || validationObjectCount != 939) {

            throw new IllegalStateException(
                "YOLO development split counts changed."
            );
        }


        System.out.println();
        System.out.println(
            "Classes:"
        );

        for (int i = 0;
             i < CLASSES.length;
             i++) {

            System.out.println(
                i + " = " + CLASSES[i]
            );
        }


        System.out.println();
        System.out.println(
            "YOLO DATASET EXPORT: PASS"
        );

        System.out.println(
            "Output: "
            + OUTPUT
        );
    }
}
