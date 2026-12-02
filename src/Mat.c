#include "Mat.h"
#include <stdio.h>
#include <string.h>


void mat_fun(Mat m, int f(void)){
    for(uint32_t i = 0; i < m.rows * m.cols; i ++){
        m.data[i] = f();
    }
}


void mat_print(Mat m){
    for(uint32_t i = 0; i < m.rows; i ++){
        for(uint32_t j = 0; j < m.cols; j ++){
            printf("%6.2f", m.data[i * m.cols + j]);
        }
        printf("\n");
    }
}

void mat_mul(Mat c, Mat a, Mat b){
    memset(c.data, 0, c.cols * c.cols * sizeof(*c.data));
    for(uint32_t i = 0; i < c.rows; i ++){
        for(uint32_t k = 0; k < a.cols; k ++){
            for(uint32_t j = 0; j < c.cols; j ++){
                c.data[i * c.cols + j] = a.data[i * a.cols + k] * b.data[k * b.cols + j];
            }
        }
    }
}



