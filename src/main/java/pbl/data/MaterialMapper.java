package pbl.data;

import java.util.LinkedHashMap;
import java.util.Map;

public class MaterialMapper {

    public enum Material {
        PLASTIC,
        METAL,
        GLASS,
        PAPER_CARDBOARD,
        NON_TARGET
    }

    private static final Map<String, Material> MAPPING =
        new LinkedHashMap<>();

    static {

        // Metal
        add(Material.METAL,
            "Aluminium foil",
            "Metal bottle cap",
            "Food Can",
            "Aerosol",
            "Drink can",
            "Metal lid",
            "Pop tab",
            "Scrap metal"
        );

        // Glass
        add(Material.GLASS,
            "Glass bottle",
            "Broken glass",
            "Glass cup",
            "Glass jar"
        );

        // Paper and cardboard
        add(Material.PAPER_CARDBOARD,
            "Carded blister pack",
            "Toilet tube",
            "Other carton",
            "Egg carton",
            "Drink carton",
            "Corrugated carton",
            "Meal carton",
            "Pizza box",
            "Paper cup",
            "Magazine paper",
            "Wrapping paper",
            "Normal paper",
            "Paper bag",
            "Plastified paper bag",
            "Paper straw"
        );

        // Plastic
        add(Material.PLASTIC,
            "Aluminium blister pack",
            "Other plastic bottle",
            "Clear plastic bottle",
            "Plastic bottle cap",
            "Disposable plastic cup",
            "Other plastic cup",
            "Plastic lid",
            "Other plastic",
            "Plastic film",
            "Six pack rings",
            "Garbage bag",
            "Other plastic wrapper",
            "Single-use carrier bag",
            "Polypropylene bag",
            "Crisp packet",
            "Spread tub",
            "Tupperware",
            "Disposable food container",
            "Other plastic container",
            "Plastic glooves",
            "Plastic utensils",
            "Squeezable tube",
            "Plastic straw"
        );

        // Contaminants, foam and uncertain materials
        add(Material.NON_TARGET,
            "Battery",
            "Food waste",
            "Tissues",
            "Foam cup",
            "Foam food container",
            "Rope & strings",
            "Shoe",
            "Styrofoam piece",
            "Unlabeled litter",
            "Cigarette"
        );
    }

    private static void add(
            Material material,
            String... categories) {

        for (String category : categories) {
            MAPPING.put(category, material);
        }
    }

    public static Material getMaterial(
            String tacoCategory) {

        return MAPPING.get(tacoCategory);
    }

    public static Map<String, Material> getMapping() {
        return Map.copyOf(MAPPING);
    }

    public static void main(String[] args) {

        System.out.println(
            "===== TACO MATERIAL MAPPING ====="
        );

        System.out.println(
            "Categories mapped: " + MAPPING.size()
        );

        for (Map.Entry<String, Material> entry
                : MAPPING.entrySet()) {

            System.out.printf(
                "%-30s -> %s%n",
                entry.getKey(),
                entry.getValue()
            );
        }
    }
}
