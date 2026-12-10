#include "loss_activations.h"
#include "matrix.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

const float BCE_EPS = 1e-7f;

float ReLU(float x) { return (x > 0 ? x : 0); }

float ReLU_deriv(float x) { return (x > 0 ? 1.0f : 0); }

float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

float sigmoid_deriv(float x) {
    float sig = sigmoid(x);
    return sig * (1.0f - sig);
}

float binary_cross_entropy(float y, float p) {
    assert(!isnan(p));
    p = fmaxf(BCE_EPS, p);
    p = fminf(p, 1.0f - BCE_EPS);
    return -(y * logf(p) + (1 - y) * logf(1 - p));
}

float binary_cross_entropy_deriv(float y, float p) {
    return -(y * 1.0f / p - (1 - y) * 1.0f / (1 - p));
}

void mat_sigmoid_bce_grad(Matrix *output, const Matrix *truth, const Matrix *probs) {
    assert(output != NULL && truth != NULL && probs != NULL);
    assert(output->mat != NULL && truth->mat != NULL && probs->mat != NULL);
    assert(truth->rows == probs->rows && truth->cols == probs->cols);
    assert(output->rows == truth->rows && output->cols == truth->cols);
    float m = (float)truth->rows;
    for (int i = 0; i < truth->rows; i++) {
        for (int j = 0; j < truth->cols; j++) {
            output->mat[i * output->cols + j] =
                (probs->mat[i * probs->cols + j] - truth->mat[i * truth->cols + j]) / m;
        }
    }
}

float mean_bce(const Matrix *truth, const Matrix *probs) {
    assert(truth != NULL && probs != NULL);
    assert(truth->mat != NULL && probs->mat != NULL);
    assert(truth->rows == probs->rows && truth->cols == probs->cols);
    float sum = 0.0f;
    for (int i = 0; i < truth->rows; i++) {
        for (int j = 0; j < truth->cols; j++) {
            sum += binary_cross_entropy(truth->mat[i * truth->cols + j], probs->mat[i * probs->cols + j]);
        }
    }
    float average = sum / truth->rows;
    return average;
}