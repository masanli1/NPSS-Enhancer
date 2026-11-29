// extremum_position 的 C 版本（与 numpy 版逐字节一致）
// 输入 mag: float32 [F*T]；输出 out: int8 [F*T]
// 2x2 窗口取 argmax（若 2x2 均值 > 4x4 均值）否则 argmin；边界 edge 延拓
#include <math.h>

static inline float at(const float *m, int F, int T, int i, int j) {
    if (i < 0) i = 0;
    if (i >= F) i = F - 1;
    if (j < 0) j = 0;
    if (j >= T) j = T - 1;
    return m[i * T + j];
}

void extremum_position_c(const float *mag, signed char *out, int F, int T) {
    for (int i = 0; i < F; ++i) {
        for (int j = 0; j < T; ++j) {
            float b[4];
            b[0] = at(mag, F, T, i,     j);
            b[1] = at(mag, F, T, i,     j + 1);
            b[2] = at(mag, F, T, i + 1, j);
            b[3] = at(mag, F, T, i + 1, j + 1);
            float m2 = (b[0] + b[1] + b[2] + b[3]) * 0.25f;

            float s4 = 0.f;
            for (int di = -1; di <= 2; ++di)
                for (int dj = -1; dj <= 2; ++dj)
                    s4 += at(mag, F, T, i + di, j + dj);
            float m4 = s4 * (1.0f / 16.0f);

            int best = 0;
            if (m2 > m4) {
                for (int k = 1; k < 4; ++k) if (b[k] > b[best]) best = k;
            } else {
                for (int k = 1; k < 4; ++k) if (b[k] < b[best]) best = k;
            }
            out[i * T + j] = (signed char)best;
        }
    }
}
