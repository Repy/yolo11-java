package info.repy.java.yolo11;

public record DetectObject(double x, double y, double w, double h, int classId, float score) {
}
