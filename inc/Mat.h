#ifndef MAT_H
#define MAT_H

#include <stdint.h>

typedef struct {
    uint32_t rows, cols;
    float *data;
}Mat;

void mat_print(Mat m);
void mat_mul(Mat c, Mat a, Mat b);
void mat_fun(Mat m, int f(void));
#endif
