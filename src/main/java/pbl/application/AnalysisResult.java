package pbl.application;

public class AnalysisResult {

    private double plastic;
    private double metal;
    private double glass;
    private double paper;
    private double nonTarget;

    private double purity;
    private double contamination;
    private double processingTime;

    private String decision;

    public AnalysisResult(
            double plastic,
            double metal,
            double glass,
            double paper,
            double nonTarget,
            double purity,
            double contamination,
            double processingTime,
            String decision) {

        this.plastic = plastic;
        this.metal = metal;
        this.glass = glass;
        this.paper = paper;
        this.nonTarget = nonTarget;

        this.purity = purity;
        this.contamination = contamination;
        this.processingTime = processingTime;

        this.decision = decision;
    }

    public double getPlastic() {
        return plastic;
    }

    public double getMetal() {
        return metal;
    }

    public double getGlass() {
        return glass;
    }

    public double getPaper() {
        return paper;
    }

    public double getNonTarget() {
        return nonTarget;
    }

    public double getPurity() {
        return purity;
    }

    public double getContamination() {
        return contamination;
    }

    public double getProcessingTime() {
        return processingTime;
    }

    public String getDecision() {
        return decision;
    }
}
