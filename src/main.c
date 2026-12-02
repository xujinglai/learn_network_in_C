#include "Mat.h"
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#define MAT_SIZE 512

/*
    ------------------优化前------------------------
    for(uint32_t i = 0; i < c.rows; i ++){
        for(uint32_t j = 0; j < c.cols; j ++){
            for(uint32_t k = 0; k < a.cols; k ++){
                c.data[i * c.cols + j] += a.data[i * a.cols + k] * b.data[k * b.cols + j];
            }
        }
    }
    使用ijk顺序
        -o0优化等级：0.414478 s
        -01优化等级：0.286895 s
        -02优化等级：0.100044 s
        -03优化等级：0.094910 s

    --------------------优化后--------------------------
    使用ikj顺序：
    for(uint32_t i = 0; i < c.rows; i ++){
        for(uint32_t k = 0; k < a.cols; k ++){
            for(uint32_t j = 0; j < c.cols; j ++){
                c.data[i * c.cols + j] += a.data[i * a.cols + k] * b.data[k * b.cols + j];
            }
        }
    }
        -o0优化等级：0.302798 s
        -01优化等级：0.083788 s
        -02优化等级：0.061470 s
        -03优化等级：0.073636 s

    -------------------总览---------------------------
    优化等级	ijk 时间	  ikj 时间	       时间减少	    速度提升
    -O0	    0.414478 s	    0.302798 s	    26.9%	    1.37×
    -O1	    0.286895 s	    0.083788 s	    70.8%	    3.42×
    -O2	    0.100044 s	    0.061470 s	    38.6%	    1.63×
    -O3	    0.094910 s	    0.073636 s	    22.4%	    1.29×
    
*/


static int64_t now_ns(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}


int main(void) {
    float *mat_data = malloc(MAT_SIZE * MAT_SIZE * 3 * sizeof(*mat_data));

    Mat a = {
        .rows = MAT_SIZE,
        .cols = MAT_SIZE,
        .data = mat_data + 0 * MAT_SIZE * MAT_SIZE,

    };
    Mat b = {
        .rows = MAT_SIZE,
        .cols = MAT_SIZE,
        .data = mat_data + 1 * MAT_SIZE * MAT_SIZE,
    };
    Mat c = {
        .rows = MAT_SIZE,
        .cols = MAT_SIZE,
        .data = mat_data + 2 * MAT_SIZE * MAT_SIZE,
    };

    mat_fun(a, rand);
    mat_fun(b, rand);

    uint64_t start_ns = now_ns();
    mat_mul(c, a, b);
    uint64_t dur_ns = now_ns() - start_ns;
    double dur_s = dur_ns / 1e9;

    printf("mat_mul time: %f s \n", dur_s);
    printf("all done\n");

    free(mat_data);

    return 0;
}
