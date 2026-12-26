package pbl.data;

import java.awt.Graphics2D;
import java.awt.geom.AffineTransform;
import java.nio.file.Files;
import java.nio.file.Path;
import com.drew.imaging.ImageMetadataReader;
import com.drew.metadata.Metadata;
import com.drew.metadata.exif.ExifIFD0Directory;
import java.awt.image.BufferedImage;
import java.io.File;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

import javax.imageio.ImageIO;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

public class TacoDataPipeline {

    private static final File ANNOTATIONS =
        new File("data/raw/TACO/data/annotations.json");

    private static final File IMAGE_ROOT =
        new File("data/raw/TACO/data");

    private final JsonNode root;

    private final Map<Integer, String> categoryNames =
        new HashMap<>();

    public TacoDataPipeline() throws Exception {

        ObjectMapper mapper = new ObjectMapper();
        root = mapper.readTree(ANNOTATIONS);

        for (JsonNode category : root.get("categories")) {

            int id = category.get("id").asInt();
            String name = category.get("name").asText();

            categoryNames.put(id, name);
        }
    }

    private void verifyMapping() {

        Set<String> official =
            new HashSet<>(categoryNames.values());

        Set<String> mapped =
            MaterialMapper.getMapping().keySet();

        Set<String> unmapped =
            new HashSet<>(official);

        unmapped.removeAll(mapped);

        System.out.println(
            "===== MATERIAL MAPPING CHECK ====="
        );

        System.out.println(
            "Official categories : " + official.size()
        );

        System.out.println(
            "Mapped categories   : " + mapped.size()
        );

        System.out.println(
            "Unmapped categories : " + unmapped.size()
        );

        if (!unmapped.isEmpty()) {
            throw new IllegalStateException(
                "Unmapped categories: " + unmapped
            );
        }

        System.out.println("Mapping check: PASS");
    }

    private void showMaterialDistribution() {

        EnumMap<MaterialMapper.Material, Integer>
            objectCounts =
            new EnumMap<>(
                MaterialMapper.Material.class
            );

        EnumMap<MaterialMapper.Material, Set<Integer>>
            imageSets =
            new EnumMap<>(
                MaterialMapper.Material.class
            );

        for (MaterialMapper.Material material
                : MaterialMapper.Material.values()) {

            objectCounts.put(material, 0);
            imageSets.put(material, new HashSet<>());
        }

        for (JsonNode annotation
                : root.get("annotations")) {

            int categoryId =
                annotation.get("category_id").asInt();

            int imageId =
                annotation.get("image_id").asInt();

            String category =
                categoryNames.get(categoryId);

            MaterialMapper.Material material =
                MaterialMapper.getMaterial(category);

            if (material == null) {
                throw new IllegalStateException(
                    "No material mapping for: "
                    + category
                );
            }

            objectCounts.put(
                material,
                objectCounts.get(material) + 1
            );

            imageSets.get(material).add(imageId);
        }

        int total =
            root.get("annotations").size();

        System.out.println();
        System.out.println(
            "===== MATERIAL DISTRIBUTION ====="
        );

        System.out.printf(
            "%-18s %10s %10s %10s%n",
            "Material",
            "Objects",
            "Share",
            "Images"
        );

        for (MaterialMapper.Material material
                : MaterialMapper.Material.values()) {

            int count =
                objectCounts.get(material);

            double percentage =
                100.0 * count / total;

            System.out.printf(
                "%-18s %10d %9.2f%% %10d%n",
                material,
                count,
                percentage,
                imageSets.get(material).size()
            );
        }

        System.out.println();
        System.out.println(
            "Total object annotations: " + total
        );
    }

    private void checkImages() throws Exception {

        int total = root.get("images").size();

        int readable = 0;
        int missing = 0;
        int unreadable = 0;

        int exactDimensions = 0;
        int swappedDimensions = 0;
        int otherMismatch = 0;

        for (JsonNode record : root.get("images")) {

            String fileName =
                record.get("file_name").asText();

            int expectedWidth =
                record.get("width").asInt();

            int expectedHeight =
                record.get("height").asInt();

            File file =
                new File(IMAGE_ROOT, fileName);

            if (!file.exists()) {
                missing++;
                continue;
            }

            BufferedImage image =
                ImageIO.read(file);

            if (image == null) {
                unreadable++;
                continue;
            }

            readable++;

            int actualWidth = image.getWidth();
            int actualHeight = image.getHeight();

            if (actualWidth == expectedWidth
                    && actualHeight == expectedHeight) {

                exactDimensions++;

            } else if (
                actualWidth == expectedHeight
                    && actualHeight == expectedWidth) {

                swappedDimensions++;

            } else {

                otherMismatch++;

                if (otherMismatch <= 5) {

                    System.out.printf(
                        "Dimension mismatch: %s "
                        + "expected=%dx%d actual=%dx%d%n",
                        fileName,
                        expectedWidth,
                        expectedHeight,
                        actualWidth,
                        actualHeight
                    );
                }
            }
        }

        System.out.println();
        System.out.println(
            "===== IMAGE INTEGRITY CHECK ====="
        );

        System.out.println(
            "Images listed              : " + total
        );

        System.out.println(
            "Readable images            : " + readable
        );

        System.out.println(
            "Missing files              : " + missing
        );

        System.out.println(
            "Unreadable files           : " + unreadable
        );

        System.out.println(
            "Exact dimensions           : "
            + exactDimensions
        );

        System.out.println(
            "Width/height swapped       : "
            + swappedDimensions
        );

        System.out.println(
            "Other dimension mismatches : "
            + otherMismatch
        );

        if (missing == 0 && unreadable == 0) {

            System.out.println(
                "Image readability: PASS"
            );

        } else {

            System.out.println(
                "Image readability: REVIEW REQUIRED"
            );
        }
    }

    public static void main(String[] args)
            throws Exception {

        System.out.println(
            "========================================"
        );

        System.out.println(
            " TACO DATA PIPELINE — DATASET AUDIT"
        );

        System.out.println(
            "========================================"
        );

        TacoDataPipeline pipeline =
            new TacoDataPipeline();

        pipeline.verifyMapping();
        pipeline.showMaterialDistribution();
        pipeline.checkImages();

        System.out.println();
        System.out.println(
            "Dataset audit stage completed."
        );
    }
}
