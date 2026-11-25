#include "matrix.h"

#ifndef XOR_H

#define XOR_H
typedef struct {
    Matrix Weights;
    Matrix Bias;
    Matrix Z;
    Matrix A;
    Matrix dZ;
    Matrix dW;
    Matrix dB;
} XOR_layer;

#endif