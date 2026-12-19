#include <string.h>
#include <stdio.h>
#include <inttypes.h>
#include <math.h>



#define __STDC_FORMAT_MACROS 1

#include <stdlib.h>
#include <stddef.h>
#include <inttypes.h>

#ifdef BOINC
  #include "boinc_api.h"
#if defined _WIN32 || defined _WIN64
  #include "boinc_win.h"
#endif
#endif

#define GPU_ASSERT(code) gpuAssert((code), __FILE__, __LINE__)
inline void gpuAssert(cudaError_t code, const char *file, int line) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s (code %d) %s %d\n", cudaGetErrorString(code), code, file, line);
    exit(code);
  }
}

///=============================================================================
///                      Compiler and Platform Features
///=============================================================================

struct Result {
    uint64_t world_seed;
    int32_t x;
    int32_t z;
};

#define NUM_RESULTS 5012
// __managed__ Result results[NUM_RESULTS];
// __managed__ unsigned long long int result_count = 0;

typedef int8_t      i8;
typedef uint8_t     u8;
typedef int16_t     i16;
typedef uint16_t    u16;
typedef int32_t     i32;
typedef uint32_t    u32;
typedef int64_t     i64;
typedef uint64_t    u64;
typedef float       f32;
typedef double      f64;


#define STRUCT(S) typedef struct S S; struct S

#if __GNUC__

#define IABS(X)                 __builtin_abs(X)
#define PREFETCH(PTR,RW,LOC)    __builtin_prefetch(PTR,RW,LOC)
#define likely(COND)            (__builtin_expect(!!(COND),1))
#define unlikely(COND)          (__builtin_expect((COND),0))
#define ATTR(...)               __attribute__((__VA_ARGS__))
#define BSWAP32(X)              __builtin_bswap32(X)
#define UNREACHABLE()           __builtin_unreachable()

#else

#define IABS(X)                 ((int)abs(X))
#define PREFETCH(PTR,RW,LOC)
#define likely(COND)            (COND)
#define unlikely(COND)          (COND)
#define ATTR(...)
__device__ __host__ static inline uint32_t BSWAP32(uint32_t x) {
    x = ((x & 0x000000ff) << 24) | ((x & 0x0000ff00) <<  8) |
        ((x & 0x00ff0000) >>  8) | ((x & 0xff000000) >> 24);
    return x;
}
#if _MSC_VER
#define UNREACHABLE()           
#else
#define UNREACHABLE()           exit(1) // [[noreturn]]
#endif

#endif


constexpr uint64_t MOD60 = 1ull << 60;
constexpr uint64_t MASK60 = MOD60 - 1;

#define CUDA_FUNCTION __host__ __device__ __forceinline__
#define XRSR_MIX1         0xbf58476d1ce4e5b9
#define XRSR_MIX2          0x94d049bb133111eb
#define XRSR_MIX1_INVERSE  0x96de1b173f119089
#define XRSR_MIX2_INVERSE  0x319642b2d24d8ec3
#define XRSR_SILVER_RATIO  0x6a09e667f3bcc909
#define XRSR_GOLDEN_RATIO  0x9e3779b97f4a7c15

CUDA_FUNCTION uint64_t mix64(uint64_t a) {
	a = (a ^ a >> 30) * XRSR_MIX1;
	a = (a ^ a >> 27) * XRSR_MIX2;
	return a ^ a >> 31;
}

CUDA_FUNCTION uint64_t rotl64(uint64_t x, uint8_t b)
{
    return (x << b) | (x >> (64-b));
}

typedef struct {
    uint64_t lo, hi;
} Xoroshiro;

CUDA_FUNCTION static uint64_t xNextLong(Xoroshiro *xr) {
    uint64_t l = xr->lo;
    uint64_t h = xr->hi;
    uint64_t n = rotl64(l + h, 17) + l;
    h ^= l;
    xr->lo = rotl64(l, 49) ^ h ^ (h << 21);
    xr->hi = rotl64(h, 28);
    return n;
}

CUDA_FUNCTION static float xNextFloat(Xoroshiro *xr) {
    return (xNextLong(xr) >> (64-24)) * 5.9604645E-8F;
}

CUDA_FUNCTION static uint64_t xNextLongJ(Xoroshiro *xr)
{
    int32_t a = xNextLong(xr) >> 32;
    int32_t b = xNextLong(xr) >> 32;
    return ((uint64_t)a << 32) + b;
}

__device__ __forceinline__ float dot(float a, float b, float c, float d) {
    return __fmaf_ru(b, d, a * c);
}

__device__ __forceinline__ float lensq(float a, float b) {
    return __fmaf_ru(b, b, a * a);
}

template<typename T>
CUDA_FUNCTION void swap(T &a, T &b) {
    T tmp = a;
    a = b;
    b = tmp;
}

CUDA_FUNCTION uint64_t modinv64(uint64_t value) {
    uint64_t x = ((((value << 1) ^ value) & 4) << 1) ^ value;
    x += x - value * x * x;
    x += x - value * x * x;
    x += x - value * x * x;
    x += x - value * x * x;
    return x;
}

typedef struct {
    Xoroshiro internal;
} RNG; // Bruh I really didn't want to have to do this.

CUDA_FUNCTION RNG rng_new() {
    RNG rng;
    rng.internal = {0};
    return rng;
}

CUDA_FUNCTION static void rng_set_seed(RNG *rng, uint64_t seed) {
    seed ^= XRSR_SILVER_RATIO;
    rng->internal.lo = mix64(seed);
    rng->internal.hi = mix64(seed + XRSR_GOLDEN_RATIO);
}

CUDA_FUNCTION static uint64_t rng_next(RNG *rng, int32_t bits) {
    return xNextLong(&rng->internal) >> (64 - bits);
}

CUDA_FUNCTION static int32_t rng_next_int(RNG *rng, uint32_t bound) {
    uint32_t r = rng_next(rng, 31);
    uint32_t m = bound - 1;
    if ((bound & m) == 0) {
        r = (uint32_t)((uint64_t)bound * (uint64_t)r >> 31);
    }
    else {
        for (uint32_t u = r; (int32_t)(u - (r = u % bound) + m) < 0; u = rng_next(rng, 31));
    }
    return r;
}

CUDA_FUNCTION static float rng_next_float(RNG *rng) {
    return xNextFloat(&rng->internal);
}

CUDA_FUNCTION static double rng_next_double(RNG *rng) {
    int32_t i = rng_next(rng, 26);
    int32_t j = rng_next(rng, 27);
    uint64_t k = ((uint64_t)i << 27) + (uint64_t)j;
    return (double)k * (double)1.110223E-16F;
}

CUDA_FUNCTION static int rng_next_between_inclusive(RNG *rng, int i, int j) {
    return rng_next_int(rng, j - i + 1) + i;
}

CUDA_FUNCTION static uint64_t rng_next_long(RNG *rng) {
    int32_t i = rng_next(rng, 32);
    int32_t j = rng_next(rng, 32);
    uint64_t k = (uint64_t)i << 32;
    return k + (uint64_t)j;
}

CUDA_FUNCTION static uint64_t rng_set_feature_seed(RNG *rng, uint64_t p_190065_, int32_t p_190066_, int32_t p_190067_) {
    uint64_t i = p_190065_ + (uint64_t)p_190066_ + (uint64_t)(10000 * p_190067_);
    rng_set_seed(rng, i);
    return i;
}

CUDA_FUNCTION uint64_t reverse_decoration_seed(uint64_t decorator_seed, int index, int step) {
    return decorator_seed - (uint64_t)index - 10000L * (uint64_t)step;
}

CUDA_FUNCTION static uint64_t rng_set_decoration_seed(RNG *rng, uint64_t world_seed, int32_t x, int32_t z) {
    rng_set_seed(rng, world_seed);

    uint64_t a = rng_next_long(rng) | 1L;
    uint64_t b = rng_next_long(rng) | 1L;

    uint64_t k = (a * (uint64_t)x + b * (uint64_t)z) ^ world_seed;
    rng_set_seed(rng, k);
    return k;
}

// constexpr int32_t THRESH = 64;
constexpr int32_t THRESH = 36;

constexpr uint64_t CORE_CHUNK_SEED = (uint64_t)-2386500757356489706ll;
constexpr int32_t CORE_ROTATION = 2;
constexpr int32_t CORE_YLEVEL = -50;
constexpr uint64_t NUM_LAUNCHES = 1ull << 28;

typedef __align__(16) struct {
    int32_t dx, dz, height;
} Offset;

constexpr CUDA_FUNCTION bool close_enough(const Offset& o, const Offset &ref, int32_t thresh = THRESH) {
    int dx = o.dx - ref.dx;
    int dy = o.height - ref.height;
    int dz = o.dz - ref.dz;
    return (o.height > -55) && (o.height < -6) &&
           (dx*dx + dy*dy + dz*dz <= thresh);
}

CUDA_FUNCTION Offset get_position_standard(RNG *rng) {
    int dx = rng_next_int(rng, 16); // spread
    int dz = rng_next_int(rng, 16);

    int i = -144;
    int j = 16;
    int plateau = 0;

    int l = ((j-i) - plateau) / 2;
    int i1 = (j-i) - l;
    int height = i + rng_next_between_inclusive(rng, 0, i1) + rng_next_between_inclusive(rng, 0, l);

    return {dx, dz, height};
}

CUDA_FUNCTION bool get_large_diamond_position(RNG *rng, uint64_t chunk_seed) {
    (void)rng_set_feature_seed(rng, chunk_seed, 20, 6);
    return (rng_next_float(rng) < 1.0f / 9.0f);
}

CUDA_FUNCTION size_t count_veins(RNG *rng, const Offset &cmp, uint64_t chunk_seed) {
    if (!get_large_diamond_position(rng, chunk_seed)) {
        return 0;
    }
    Offset ref = get_position_standard(rng); // large
    if (!close_enough(cmp, ref)) {
        return 0;
    }    
    return 1;
}

/*
all oriented north (-Z)

0 = top left
1 = top right
2 = bottom right
3 = bottom left
*/

__constant__ int32_t offsets[4][3][2] = {
    {{0, -16}, {-16, -16}, {-16, 0}}, // 0
    {{0, -16}, {16, -16}, {16, 0}}, // 1
    {{0, 16}, {16, 16}, {16, 0}}, // 2
    {{0, 16}, {-16, 16}, {-16, 0}}, // 3
};

__constant__ int32_t cmp_offsets[4][3][2] = {
    {{0, 16}, {16, 16}, {16, 0}},
    {{16, 16}, {0, 16}, {0, 0}},
    {{16, 0}, {0, 0}, {0, 16}},
    {{0, 0}, {16, 0}, {16, 16}}
};

__device__ __forceinline__ void check(uint64_t world_seed, int32_t x, int32_t z, Result *out, unsigned long long *result_count) {
    size_t count = 0;
    RNG rng = rng_new();

    #pragma unroll
    for (int32_t i = 0; i < 3; i++) {
        int32_t *offset = offsets[CORE_ROTATION][i];
        int32_t *cmp_offset = cmp_offsets[CORE_ROTATION][i];

        Offset cmp = {cmp_offset[0], cmp_offset[1], CORE_YLEVEL};
        uint64_t c = rng_set_decoration_seed(&rng, world_seed, x + offset[0], z + offset[1]);
        count += count_veins(&rng, cmp, c);
    }

    if (count >= 1) {
        unsigned long long i = atomicAdd(result_count, 1ull);
        if (i < NUM_RESULTS) {
            out[i] = {
                world_seed,
                x,
                z,
            };
        } 
    }
}

#define hi32(x) (int32_t)(x >> 32)

__device__ int32_t mul128div60(int64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    return ((__int128)a * b + (MOD60 >> 1)) >> 60;
#else
    uint64_t lo = a * b;
    uint64_t hi = __mul64hi(a, b);
    uint64_t mid = (lo >> 32) + (hi << 32);
    return (mid + (UINT64_C(1) << (60 - 1 - 32))) >> (60 - 32);
#endif
}

__global__ void kernel(uint64_t s, Result *out, unsigned long long *result_count) {
    uint64_t upper60 = (uint64_t)threadIdx.x + (uint64_t)blockDim.x * (uint64_t)blockIdx.x + s;
    uint64_t world_seed = (upper60 << 4) | (CORE_CHUNK_SEED & 0xF);

    uint64_t target = ((CORE_CHUNK_SEED ^ world_seed) >> 4) & MASK60;

    Xoroshiro xr = {mix64(world_seed ^ XRSR_SILVER_RATIO), mix64((world_seed ^ XRSR_SILVER_RATIO) + XRSR_GOLDEN_RATIO)};
    uint64_t a = (xNextLongJ(&xr) | 1L);
    uint64_t b = (xNextLongJ(&xr) | 1L);

    int64_t binv = modinv64(b);
    int64_t new_z_center = ((binv * target) & MASK60);

    int64_t c = (-a * binv);
    int64_t a0 = 0;   
    int64_t a1 = MOD60;
    int64_t b0 = 1;      
    int64_t b1 = c << 4 >> 4;
    
    #pragma unroll
    for (int i = 0; i < 12; i++) {
        int32_t hi32_b0 = hi32(b0);
        int32_t hi32_b1 = hi32(b1);
        float d0 = dot(hi32(a0), hi32(a1), hi32_b0, hi32_b1);
        float d1 = lensq(hi32_b0, hi32_b1);
        int32_t q = __float2int_rn(d0 / d1);
        a0 -= q * b0;
        a1 -= q * b1;
        swap(a0, b0);
        swap(a1, b1);
    }

    // return ((__int128)a * b + (MOD_60 >> 1)) >> 60;
    // int32_t lx = ((__int128)(-a0) * -new_z_center + (1ull << 59)) >> 60;
    // int32_t lz = ((__int128)(+b0) * -new_z_center + (1ull << 59)) >> 60;

    int32_t lx = mul128div60(-a0, -new_z_center);
    int32_t lz = mul128div60(+b0, -new_z_center);

    int32_t x = lx * b0 + lz * a0;
    int32_t z = lx * b1 + lz * a1 + new_z_center;

    uint64_t result = (a * x + b * z) & MASK60;
    if (!(result ^ target) && x < 1875000 && x > -1875000 && z < 1875000 && z > -1875000) {
        check(world_seed, x << 4, z << 4, out, result_count);
        // printf("%lu %d %d\n", world_seed, x << 4, z << 4);
    }
}

#include <time.h>
#include <chrono>
using namespace std::chrono;

#ifdef __GNUC__

#include <unistd.h>
#include <sys/time.h>

#endif

/*
    You can add anything you want to checkpoint_vars.
    Be sure to update the checkpointing sections below to reflect the new item in the struct (to save the data into the struct and then to disk)
*/
struct checkpoint_vars {
    unsigned long long offset;
    uint64_t elapsed_chkpoint;
    uint64_t seeds_bytes; // length of seeds.txt at the checkpoint
};

uint64_t elapsed_chkpoint = 0;

static void truncate_file(const char *path, uint64_t len) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        return;
    }
    char *buf = (char *)malloc(len ? len : 1);
    size_t n = fread(buf, 1, len, file);
    fclose(file);
    file = fopen(path, "wb");
    fwrite(buf, 1, n, file);
    fclose(file);
    free(buf);
}

#include <assert.h>

constexpr size_t MIN_VEIN = 90;

namespace validator {
typedef struct {
    int x, y, z;
    bool visited;
} Coord;

typedef struct {
    Coord *items;
    size_t capacity;
    size_t size;
} Coords;

typedef struct {
    Coords coords;
} Blob;

typedef struct {
    Blob *items;
    size_t capacity;
    size_t size;
} Blobs;

Coords coords_new() {
    return Coords{(Coord *)malloc(5 * sizeof(Coord)), 5, 0};
}

Blob blob_new() {
    return Blob{coords_new()};
}

void coords_append(Coords *coords, Coord c) {
    if (coords->size >= coords->capacity) {
        coords->capacity *= 2;
        coords->items = (Coord *)realloc(coords->items, coords->capacity * sizeof(*coords->items));
    }
    coords->items[coords->size++] = c;
}

void coords_free(Coords *coords) {
    free(coords->items);
}

void blobs_free(Blobs *blobs) {
    for (size_t i = 0; i < blobs->size; i++) {
        coords_free(&blobs->items[i].coords);
    }
    free(blobs->items);
}

Blobs blobs_new() {
    return Blobs{(Blob *)malloc(5 * sizeof(Blob)), 5, 0};
}

void blobs_append(Blobs *blobs, Blob b) {
    if (blobs->size >= blobs->capacity) {
        blobs->capacity *= 2;
        blobs->items = (Blob *)realloc(blobs->items, blobs->capacity * sizeof(*blobs->items));
    }
    blobs->items[blobs->size++] = b;
}

bool should_skip_air(RNG *rng, float discard_chance) {
    if (discard_chance <= 0.0) {
        return true;
    }
    else if (discard_chance >= 1.0) {
        return false;
    }
    else {
        bool r = rng_next_float(rng) >= discard_chance;
        return r;
    }
}

bool can_place(RNG *rng, int i, int y, float discard_chance) {
    if (!true) { // assume we're in an ideal chunk where all checks pass
        return false;
    }
    else if (should_skip_air(rng, discard_chance)) {
        return true;
    }
    else {
        return true;
    }
}

const double PI = 3.1415926535897932384626;

static double lerp(double p_14140_, double p_14141_, double p_14142_) {
    return p_14141_ + p_14140_ * (p_14142_ - p_14141_);
}

bool doPlace(RNG *rng, double p_225175_, double p_225176_, double p_225177_, double p_225178_, double p_225179_, double p_225180_, int p_225181_, int p_225182_, int p_225183_, int p_225184_, int p_225185_, int *rng_calls, int size, float discard_chance, Coords *coords) {
    int i = 0;
    bool bitset[2048] = {0};

    int j = size;
    double adouble[64 * 4];

    for(int k = 0; k < j; ++k) {
        float f = (float)k / (float)j;
        double d0 = lerp((double)f, p_225175_, p_225176_);
        double d1 = lerp((double)f, p_225179_, p_225180_);
        double d2 = lerp((double)f, p_225177_, p_225178_);
        double d = rng_next_double(rng);
        double d3 = d * (double)j / 16.0;
        double d4 = ((double)(sinf((float)PI * f) + 1.0F) * d3 + 1.0) / 2.0;
        adouble[k * 4 + 0] = d0;
        adouble[k * 4 + 1] = d1;
        adouble[k * 4 + 2] = d2;
        adouble[k * 4 + 3] = d4;
    }

    for(int l3 = 0; l3 < j - 1; ++l3) {
        if (!(adouble[l3 * 4 + 3] <= 0.0)) {
            for(int i4 = l3 + 1; i4 < j; ++i4) {
                if (!(adouble[i4 * 4 + 3] <= 0.0)) {
                    double d8 = adouble[l3 * 4 + 0] - adouble[i4 * 4 + 0];
                    double d10 = adouble[l3 * 4 + 1] - adouble[i4 * 4 + 1];
                    double d12 = adouble[l3 * 4 + 2] - adouble[i4 * 4 + 2];
                    double d14 = adouble[l3 * 4 + 3] - adouble[i4 * 4 + 3];
                    if (d14 * d14 > d8 * d8 + d10 * d10 + d12 * d12) {
                        if (d14 > 0.0) {
                            adouble[i4 * 4 + 3] = -1.0;
                        } else {
                            adouble[l3 * 4 + 3] = -1.0;
                        }
                    }
                }
            }
        }
    }

    for(int j4 = 0; j4 < j; ++j4) {
        double d9 = adouble[j4 * 4 + 3];
        if (!(d9 < 0.0)) {
            double d11 = adouble[j4 * 4 + 0];
            double d13 = adouble[j4 * 4 + 1];
            double d15 = adouble[j4 * 4 + 2];
            int k4 = fmax(floor(d11 - d9), (double)p_225181_);
            int l =  fmax(floor(d13 - d9), (double)p_225182_);
            int i1 = fmax(floor(d15 - d9), (double)p_225183_);
            int j1 = fmax(floor(d11 + d9), (double)k4);
            int k1 = fmax(floor(d13 + d9), (double)l);
            int l1 = fmax(floor(d15 + d9), (double)i1);

            for(int i2 = k4; i2 <= j1; ++i2) {
                double d5 = ((double)i2 + 0.5 - d11) / d9;
                if (d5 * d5 < 1.0) {
                    for(int j2 = l; j2 <= k1; ++j2) {
                        double d6 = ((double)j2 + 0.5 - d13) / d9;
                        if (d5 * d5 + d6 * d6 < 1.0) {
                            for(int k2 = i1; k2 <= l1; ++k2) {
                                double d7 = ((double)k2 + 0.5 - d15) / d9;
                                if (d5 * d5 + d6 * d6 + d7 * d7 < 1.0 && !(j2 < -64 || j2 >= 300)) {
                                    int l2 = i2 - p_225181_ + (j2 - p_225182_) * p_225184_ + (k2 - p_225183_) * p_225184_ * p_225185_;
                                    if (!bitset[l2]) {
                                        bitset[l2] = true;
                                        if (can_place(rng, 1, j2, discard_chance)) {
                                            coords_append(coords, Coord{i2, j2, k2, false});
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return i > 0;
}

void place(RNG *rng, int x, int y, int z, int size, float discard_chance, Coords *coords) {
    int rng_calls = 0;
    float f = rng_next_float(rng) * PI;
    float f1 = (float)size / 8.0f;

    int i = ceil(((float)size / 16.0F * 2.0F + 1.0F) / 2.0F);
    double d0 = (double)x + sinf((double)f) * (double)f1;
    double d1 = (double)x - sinf((double)f) * (double)f1;
    double d2 = (double)z + cosf((double)f) * (double)f1;
    double d3 = (double)z - cosf((double)f) * (double)f1;

    int j = 2;
    int _1 = rng_next_int(rng, 3);
    int _2 = rng_next_int(rng, 3);
    double d4 = (double)(y + _1 - 2);
    double d5 = (double)(y + _2 - 2);
    rng_calls+=2;
    int k = x - ceil(f1) - i;
    int l = y - 2 - i;
    int i1 = z - ceil(f1) - i;
    int j1 = 2 * (ceil(f1) + i);
    int k1 = 2 * (2 + i);

    bool res = doPlace(rng, d0, d1, d2, d3, d4, d5, k, l, i1, j1, k1, &rng_calls, size, discard_chance, coords);
}

Coord offset_new(int dx, int dz, int height) {
    return Coord{dx, height, dz, false};
}

Coord get_position_standard(RNG *rng) {
    int dx = rng_next_int(rng, 16); // spread
    int dz = rng_next_int(rng, 16);

    int i = -144;
    int j = 16;
    int plateau = 0;

    int l = ((j-i) - plateau) / 2;
    int i1 = (j-i) - l;
    int height = i + rng_next_between_inclusive(rng, 0, i1) + rng_next_between_inclusive(rng, 0, l);

    return offset_new(dx, dz, height);
}

void large_diamond_coords(RNG *rng, Coords *coords, uint64_t chunk_seed, Coord *ref) {
    (void)rng_set_feature_seed(rng, chunk_seed, 20, 6);
    if (rng_next_float(rng) < 1.0F / (float)9.0) {
        Coord c = validator::get_position_standard(rng); // large
        (*ref) = c;
        place(rng, c.x, c.y, c.z, 12, 0.7, coords);
    }
}

void medium_diamond_coords(RNG *rng, Coords *coords, uint64_t chunk_seed, Coord *ref) {
    (void)rng_set_feature_seed(rng, chunk_seed, 19, 6);

    for (int i = 0; i < 2; i++) {
        int dx = rng_next_int(rng, 16);
        int dz = rng_next_int(rng, 16);

        int height = rng_next_between_inclusive(rng, -64, -4);
        Coord c = Coord{dx, height, dz, false};
        place(rng, c.x, c.y, c.z, 8, 0.5, coords);
    }
}

void small_diamond_coords(RNG *rng, Coords *coords, uint64_t chunk_seed, Coord *ref) {
    uint64_t feature_seed = rng_set_feature_seed(rng, chunk_seed, 18, 6);
    for (int i = 0; i < 7; i++) {
        Coord c = validator::get_position_standard(rng);
        place(rng, c.x, c.y, c.z, 4, 0.5, coords);
    }
}

void buried_diamond_coords(RNG *rng, Coords *coords, uint64_t chunk_seed, Coord *ref) {
    (void)rng_set_feature_seed(rng, chunk_seed, 21, 6);

    for (int i = 0; i < 4; i++) {
        Coord c = validator::get_position_standard(rng);
        place(rng, c.x, c.y, c.z, 8, 1.0, coords);
    }
}

Coords get_positions(uint64_t chunk_seed) {
    Coords coords = coords_new();
    RNG rng = rng_new();

    Coord ref = {0};
    large_diamond_coords(&rng, &coords, chunk_seed, &ref);
    small_diamond_coords(&rng, &coords, chunk_seed, &ref);
    medium_diamond_coords(&rng, &coords, chunk_seed, &ref);
    buried_diamond_coords(&rng, &coords, chunk_seed, &ref);

    Coords final_coords = coords_new();
    for (size_t i = 0; i < coords.size; i++) {
        Coord *coord = &coords.items[i];
        bool include = true;
        for (size_t j = 0; j < final_coords.size; j++) {
            Coord *coord2 = &final_coords.items[j];
            if (coord->x == coord2->x && coord->y == coord2->y && coord->z == coord2->z) {
                include = false;
                break;
            }
        }
        if (include) {
            coords_append(&final_coords, *coord);
        }
    }

    coords_free(&coords);
    return final_coords;
}

void visit(Coords *all_coords, Coord c, Blob *current_blob) {
    bool valid = false;
    Coord *coord_ref = NULL;
    for (size_t i = 0; i < all_coords->size; i++) {
        Coord *co = &all_coords->items[i];
        if (co->x == c.x && co->y == c.y && co->z == c.z) {
            valid = true;
            coord_ref = co;
            break;
        }
    }
    if (!valid || coord_ref == NULL) {
        return;
    }
    if (coord_ref->visited) {
        return;
    }

    coord_ref->visited = true;
    coords_append(&current_blob->coords, c);

    for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dz = -1; dz <= 1; dz++) {
                if (dx == 0 && dy == 0 && dz == 0) { // the stupid case
                    continue;
                }
                visit(all_coords, Coord{c.x + dx, c.y + dy, c.z + dz, false}, current_blob);
            }
        }
    }
}

Blobs get_blobs(Coords *coords) {
    Blobs blobs = blobs_new();
    for (size_t i = 0; i < coords->size; i++) {
        Coord *c = &coords->items[i];
        if (c->visited) {
            continue;
        }
        Blob blob = blob_new();
        visit(coords, *c, &blob);
        blobs_append(&blobs, blob);
    }
    return blobs;
}

size_t count_veins(uint64_t world_seed, int32_t x, int32_t z) {
    // assert(x % 16 == 0 && z % 16 == 0);
    RNG rng = rng_new();

    Coords final_coords = coords_new();
    for (int dx = -16; dx <= 16; dx += 16) {
        for (int dz = -16; dz <= 16; dz += 16) {
            uint64_t chunk_seed = rng_set_decoration_seed(&rng, world_seed, x + dx, z + dz);
            Coords coords = get_positions(chunk_seed);
            for (size_t i = 0; i < coords.size; i++) {
                Coord *c = &coords.items[i];
                Coord nc = offset_new(c->x + dx, c->z + dz, c->y);
                bool include = true;
                for (size_t j = 0; j < final_coords.size; j++) {
                    Coord *cc = &final_coords.items[j];
                    if (nc.x == cc->x && nc.y == cc->y && nc.z == cc->z) {
                        include = false;
                        break;
                    }
                }
                if (include) {
                    coords_append(&final_coords, nc);
                }
            }
            coords_free(&coords);
        }
    }

    Blobs blobs = get_blobs(&final_coords);

    size_t max_size = 0;
    for (size_t i = 0; i < blobs.size; i++) {
        Blob *blob = &blobs.items[i];
        max_size = fmax(max_size, blob->coords.size);
    }

    coords_free(&final_coords);
    blobs_free(&blobs);

    return max_size;
}
} 

void run_cpu_checking(FILE *seedsout, uint64_t s, uint64_t block_min, uint64_t block_max, uint64_t& checkpointTemp, std::chrono::time_point<std::chrono::high_resolution_clock,std::chrono::high_resolution_clock::duration
> start, unsigned long long result_count, Result *results) {
    if (result_count > NUM_RESULTS) {
        fprintf(stderr, "Error: %llu results in launch %llu, buffer holds %d\n", result_count, (unsigned long long)s, NUM_RESULTS);
        exit(1);
    }
    for (unsigned long long i = 0; i < result_count; i++){
        Result r = results[i];
        size_t size = validator::count_veins(r.world_seed, r.x, r.z);
        if (size >= MIN_VEIN) {
            fprintf(seedsout,"%lld %d %d %zu\n", r.world_seed, r.x, r.z, size);
        }
    }
    result_count = 0;
    fflush(seedsout);

    checkpointTemp += 1;
    #ifdef BOINC
    if(checkpointTemp >= 15 || boinc_time_to_checkpoint()){
        //Checkpointing for BOINC
        auto checkpoint_end = high_resolution_clock::now();
        auto duration = duration_cast<milliseconds>(checkpoint_end - start);
        boinc_begin_critical_section(); // Boinc should not interrupt this
        
        // Checkpointing section below
        boinc_delete_file("checkpoint.txt"); // Don't touch, same func as normal fdel
        FILE *checkpoint_data = boinc_fopen("checkpoint.txt", "wb");
        struct checkpoint_vars data_store;
        data_store.offset = s + 1 - block_min;
        data_store.elapsed_chkpoint = elapsed_chkpoint + duration.count();
        data_store.seeds_bytes = (uint64_t)ftell(seedsout);
        fwrite(&data_store, sizeof(data_store), 1, checkpoint_data);
        fclose(checkpoint_data);
        checkpointTemp = 0;
        boinc_end_critical_section();
        boinc_checkpoint_completed(); // Checkpointing completed
    }
    //Update boinc client with percentage
    double frac = (double)(s+1 - block_min) / (double)(block_max - block_min);
    boinc_fraction_done(frac);

    #endif
}

int main(int argc, char **argv) {

    /*
        The way this has been written, each loop, it calls 32768 * 32 (1048576) kernel threads that each individually run a single seed.
        We refer to these loops as "blocks" of seeds in this code.
        --start defines the starting block (--start 0 begins at seed 0, --start 1 begins at seed 1048576, --start 2 begins at 2097152)
        --end defines the ending block (--end 0 finishes at seed 0, --end 1 finishes at seed 1048576, --end 3 begins at seed 2097152)
        --device defines which GPU ID runs the cuda kernels. You can check this using nvidia-smi if you're running standalone. Otherwise, if you're running on BOINC, this parameter is unneeded on modern clients. Keep it implemented for old clients.
    */
    uint64_t block_min = 0;
    uint64_t block_max = 0;
    uint64_t checked = 0;
    int device = 0;
    for (int i = 1; i < argc; i += 2) {
		const char *param = argv[i];
		if (strcmp(param, "-d") == 0 || strcmp(param, "--device") == 0) {
			device = atoi(argv[i + 1]);
		} else if (strcmp(param, "-s") == 0 || strcmp(param, "--start") == 0) {
			sscanf(argv[i + 1], "%llu", &block_min);
		} else if (strcmp(param, "-e") == 0 || strcmp(param, "--end") == 0) {
			sscanf(argv[i + 1], "%llu", &block_max);
		} 
        else {
			fprintf(stderr,"Unknown parameter: %s\n", param);
        }
    }
    if (block_max > NUM_LAUNCHES || block_min > block_max) {
        fprintf(stderr, "Error: need 0 <= --start <= --end <= %llu\n", (unsigned long long)NUM_LAUNCHES);
        return 1;
    }
    uint64_t offsetStart = 0;
    //GPU Params
	uint64_t blocks = 16777216;
	uint64_t threads = 256;
    //BOINC
  	#ifdef BOINC

        BOINC_OPTIONS options;
        boinc_options_defaults(options);
	    options.normal_thread_priority = true;
        boinc_init_options(&options);
        APP_INIT_DATA aid;
	    boinc_get_init_data(aid);
        if (aid.gpu_device_num >= 0) {
            //If BOINC client provided us a device ID
		    device = aid.gpu_device_num;
		    fprintf(stderr,"boinc gpu %i gpuindex: %i \n", aid.gpu_device_num, device);
		} else {
            //If BOINC client did not provide us a device ID
            device = -5;
            for (int i = 1; i < argc; i += 2) {
                //Check for a --device flag, just in case we missed it earlier, use it if it's available. For older clients primarily.
              	if(strcmp(argv[i], "--device") == 0){
                    sscanf(argv[i + 1], "%i", &device);
                }
  
            }
            if(device == -5){
                fprintf(stderr, "Error: No --device parameter provided! Defaulting to device 0...\n");
                device = 0;
            }
		    fprintf(stderr,"stndalone gpuindex %i (aid value: %i)\n", device, aid.gpu_device_num);
	    }

        FILE *checkpoint_data = boinc_fopen("checkpoint.txt", "rb");
        if(!checkpoint_data){
            //No checkpoint file was found. Proceed from the beginning.
            fprintf(stderr, "No checkpoint to load\n");

        }
        else{
            //Load from checkpoint. You can put any data in data_store that you need to keep between runs of this program.
            boinc_begin_critical_section();
            struct checkpoint_vars data_store;
            (void)(fread(&data_store, sizeof(data_store), 1, checkpoint_data));
            offsetStart = data_store.offset;
            elapsed_chkpoint = data_store.elapsed_chkpoint;
            truncate_file("seeds.txt", data_store.seeds_bytes);
            fprintf(stderr, "Checkpoint loaded, task time %d ms, seed pos: %llu\n", elapsed_chkpoint, offsetStart);
            fclose(checkpoint_data);
            boinc_end_critical_section();
        }
    #endif
    cudaSetDevice(device);

    Result *results[2];
    unsigned long long *result_counts[2];
    // thanks for the fix Pavloh :)
    GPU_ASSERT(cudaMallocHost(&results[0], sizeof(Result) * NUM_RESULTS));
    GPU_ASSERT(cudaMallocHost(&results[1], sizeof(Result) * NUM_RESULTS));
    GPU_ASSERT(cudaMallocHost(&result_counts[0], sizeof(unsigned long long)));
    GPU_ASSERT(cudaMallocHost(&result_counts[1], sizeof(unsigned long long)));

    auto start = high_resolution_clock::now();
	printf("starting...\n");
    uint64_t checkpointTemp = 0;
    FILE* seedsout = fopen("seeds.txt", "a");

    uint64_t steps = (uint64_t)block_max - ((uint64_t)block_min + offsetStart);
    for (uint64_t step = 0; step <= steps; step++) {
        int cur = step % 2;
        int prev = (step - 1) % 2;

        if (step < steps) {
            uint64_t s = (uint64_t)block_min + offsetStart + step;
            *result_counts[cur] = 0;
            kernel<<<blocks, threads>>>(blocks * threads * s, results[cur], result_counts[cur]);
            GPU_ASSERT(cudaPeekAtLastError());
        }
        if (step > 0) {
            uint64_t s = (uint64_t)block_min + offsetStart + (step - 1);
            run_cpu_checking(seedsout, s, block_min,block_max, checkpointTemp, start, *result_counts[prev], results[prev]); 
        }
        if (step < steps) {
            cudaDeviceSynchronize();
        }
    }

    auto end = high_resolution_clock::now();
    auto duration = duration_cast<milliseconds>(end - start);
    checked = blocks*threads*(block_max - block_min);
    fprintf(stderr, "checked = %" PRIu64 "\n", checked);
    fprintf(stderr, "time taken = %f\n", (double)duration.count()/1000.0);

	double seeds_per_second = checked / ((double)duration.count()/1000.0);
	double speedup = seeds_per_second / 199000;
	fprintf(stderr, "seeds per second: %f\n", seeds_per_second);
	// fprintf(stderr, "speedup: %fx\n", speedup);

#ifdef BOINC
    boinc_finish(0);
#endif
}
