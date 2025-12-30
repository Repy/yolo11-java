package info.repy.java.yolo11;

public class DetectObject {
    private double x;
    private double y;
    private double w;
    private double h;
    private int classId;
    private float score;

    public DetectObject( double x, double y, double w, double h, int classId, float score ) {
        this.x = x;
        this.y = y;
        this.w = w;
        this.h = h;
        this.classId = classId;
        this.score = score;
    }

    public double getX() {
        return x;
    }

    public double getY() {
        return y;
    }

    public double getW() {
        return w;
    }

    public double getH() {
        return h;
    }

    public int getClassId() {
        return classId;
    }

    public float getScore() {
        return score;
    }
}
