#include <stddef.h>
#include <stdint.h>

/* Match the Torch float32 products and binary visit-mask logic. */
__declspec(dllexport)
void roco_near_weights(
    const float *pheromone, const float *heuristic,
    const int64_t *neighbors, const int64_t *prev, const float *mask,
    int ants, int size, int width,
    int64_t *near_out, float *weight_out, uint8_t *no_near_out)
{
    for (int a = 0; a < ants; ++a) {
        const size_t city = (size_t)prev[a];
        const int64_t *near = neighbors + city * width;
        const float *local = heuristic + city * width;
        const float *visited = mask + (size_t)a * size;
        const float *trail = pheromone + city * size;
        int64_t *near_row = near_out + (size_t)a * width;
        float *weights = weight_out + (size_t)a * width;
        int has_valid = 0;
        for (int j = 0; j < width; ++j) {
            const size_t next = (size_t)near[j];
            const float available = visited[next];
            const float weighted = trail[next] * local[j];
            near_row[j] = near[j];
            weights[j] = weighted * available;
            has_valid |= available != 0.0f;
        }
        no_near_out[a] = (uint8_t)!has_valid;
        if (!has_valid)
            weights[0] = 1.0f;
    }
}