// CPU-only orthographic triangle z-buffer, reused across segmentation colors.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void rasterize_faces(const double* xyz, const int32_t* faces,
                                int64_t face_count, int width, int height,
                                int32_t* output) {
    const int64_t pixels = int64_t(width) * height;
    std::vector<double> depth(pixels, -std::numeric_limits<double>::infinity());
    std::fill(output, output + pixels, int32_t(-1));
    for (int64_t index = 0; index < face_count; ++index) {
        const double* a = xyz + int64_t(faces[3 * index]) * 3;
        const double* b = xyz + int64_t(faces[3 * index + 1]) * 3;
        const double* c = xyz + int64_t(faces[3 * index + 2]) * 3;
        const double denominator = (b[1] - c[1]) * (a[0] - c[0]) +
                                   (c[0] - b[0]) * (a[1] - c[1]);
        if (std::abs(denominator) < 1e-14) continue;
        const int left = std::max(0, int(std::floor(std::min({a[0], b[0], c[0]}))));
        const int right = std::min(width - 1, int(std::ceil(std::max({a[0], b[0], c[0]}))));
        const int top = std::max(0, int(std::floor(std::min({a[1], b[1], c[1]}))));
        const int bottom = std::min(height - 1, int(std::ceil(std::max({a[1], b[1], c[1]}))));
        for (int y = top; y <= bottom; ++y) {
            for (int x = left; x <= right; ++x) {
                const double u = ((b[1] - c[1]) * (x + .5 - c[0]) +
                                  (c[0] - b[0]) * (y + .5 - c[1])) / denominator;
                const double v = ((c[1] - a[1]) * (x + .5 - c[0]) +
                                  (a[0] - c[0]) * (y + .5 - c[1])) / denominator;
                const double w = 1 - u - v;
                if (u < -1e-9 || v < -1e-9 || w < -1e-9) continue;
                const double z = u * a[2] + v * b[2] + w * c[2];
                const int64_t pixel = int64_t(y) * width + x;
                if (z > depth[pixel]) {
                    depth[pixel] = z;
                    output[pixel] = int32_t(index);
                }
            }
        }
    }
}
