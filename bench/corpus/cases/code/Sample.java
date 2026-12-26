package demo;

import java.util.*;
import java.util.stream.Collectors;

public final class Sample {
    record Point(int x, int y) { double dist() { return Math.sqrt(x * x + y * y); } }

    public static void main(String[] args) {
        List<Point> pts = List.of(new Point(3, 4), new Point(1, 1), new Point(-6, 8));
        String out = pts.stream()
            .sorted(Comparator.comparingDouble(Point::dist))
            .map(p -> String.format("(%d,%d)=%.2f", p.x(), p.y(), p.dist()))
            .collect(Collectors.joining(" | "));
        System.out.println(out);
    }
}
