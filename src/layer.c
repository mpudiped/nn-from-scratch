#include "layer.h"
#include "loss_activations.h"
#include "matrix.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

void forward_pass(Matrix *probs, const Matrix *input, const Matrix *weights, const Matrix *bias) {
    assert(probs != NULL && input != NULL && weights != NULL && bias != NULL);
    assert(input->cols == weights->rows);
    assert(bias->rows == 1);
    assert(bias->cols == weights->cols);
    assert(probs->rows == input->rows && probs->cols == weights->cols);
    linear_forward(probs, input, weights, bias);
    mat_apply(probs, probs, sigmoid);
}

void backward_pass(Matrix *weights_grad, Matrix *bias_grad, const Matrix *input,
                   const Matrix *weights, const Matrix *probs, const Matrix *truth) {
    assert(weights_grad != NULL && bias_grad != NULL && input != NULL && weights != NULL &&
           probs != NULL && truth != NULL);
    assert(probs->rows == truth->rows && probs->cols == truth->cols);
    assert(input->rows == probs->rows);
    assert(input->cols == weights_grad->rows);
    assert(weights->rows == input->cols && weights->cols == probs->cols);
    assert(bias_grad->cols == weights_grad->cols);
    Matrix dZ = mat_init(probs->rows, probs->cols);
    mat_sigmoid_bce_grad(&dZ, truth, probs);
    linear_backward(weights_grad, bias_grad, NULL, input, weights, &dZ);
    mat_free(&dZ);
}

void linear_forward(Matrix *output, const Matrix *input, const Matrix *weights,
                    const Matrix *bias) {
    assert(output != NULL && input != NULL && weights != NULL && bias != NULL);
    assert(input->rows == output->rows);
    assert(input->cols == weights->rows);
    assert(weights->cols == bias->cols);
    assert(output->cols == weights->cols);
    assert(bias->rows == 1);
    mat_mult(output, input, weights);
    mat_add_row_vec(output, output, bias);
}

void linear_backward(Matrix *weights_grad, Matrix *bias_grad, Matrix *input_grad,
                     const Matrix *input, const Matrix *weights, const Matrix *output_grad) {
    assert(weights_grad != NULL && bias_grad != NULL && input != NULL && weights != NULL &&
           output_grad != NULL);
    assert(input->cols == weights->rows);
    if (input_grad != NULL) {
        assert(input_grad->rows == input->rows && input_grad->cols == input->cols);
    }
    assert(weights_grad->rows == weights->rows && weights_grad->cols == weights->cols);
    assert(output_grad->rows == input->rows && output_grad->cols == weights->cols);
    assert(bias_grad->cols == weights->cols);
    mat_mult_at_b(weights_grad, input, output_grad);
    mat_sum_cols(bias_grad, output_grad);
    if (input_grad != NULL) {
        mat_mult_a_bt(input_grad, output_grad, weights);
    }
}

Layer layer_create(int n, int p) {
    Layer layer = {
        .W = mat_init(n, p), .b = mat_init(1, p), .dW = mat_init(n, p), .db = mat_init(1, p)};
    return layer;
}

void layer_free(Layer *layer) {
    assert(layer != NULL);
    mat_free(&layer->W);
    mat_free(&layer->b);
    mat_free(&layer->dW);
    mat_free(&layer->db);
}

LayerCache cache_create(int m, int p) {
    LayerCache cache = {
        .Z = mat_init(m, p), .A = mat_init(m, p), .dZ = mat_init(m, p), .dA = mat_init(m, p)};
    return cache;
}

void cache_free(LayerCache *cache) {
    assert(cache != NULL);
    mat_free(&cache->Z);
    mat_free(&cache->A);
    mat_free(&cache->dZ);
    mat_free(&cache->dA);
}

void layer_weights_init(Layer *layer, int a) {
    assert(layer != NULL && a > 0);
    mat_rand_uniform(&layer->W, 1);
}

void hidden_forward(LayerCache *current_cache, const Layer *current_layer, const Matrix *input) {
    assert(input != NULL && current_layer != NULL && current_cache != NULL);
    linear_forward(&current_cache->Z, input, &current_layer->W, &current_layer->b);
    mat_apply(&current_cache->A, &current_cache->Z, ReLU);
}

void hidden_backward(Layer *current_layer, LayerCache *current_cache, Matrix *input_grad,
                     const Matrix *input) {
    assert(current_layer != NULL && current_cache != NULL && input != NULL);
    mat_apply(&current_cache->dZ, &current_cache->Z, ReLU_deriv);
    mat_element_mult(&current_cache->dZ, &current_cache->dA, &current_cache->dZ);
    linear_backward(&current_layer->dW, &current_layer->db, input_grad, input, &current_layer->W,
                    &current_cache->dZ);
}

void output_forward(LayerCache *current_cache, const Layer *current_layer, const Matrix *input) {
    assert(input != NULL && current_layer != NULL && current_cache != NULL);
    linear_forward(&current_cache->Z, input, &current_layer->W, &current_layer->b);
    mat_apply(&current_cache->A, &current_cache->Z, sigmoid);
}

void output_backward(Layer *current_layer, LayerCache *current_cache, Matrix *input_grad,
                     const Matrix *input, const Matrix *truth) {
    assert(current_layer != NULL && current_cache != NULL && input != NULL && truth != NULL);
    mat_sigmoid_bce_grad(&current_cache->dZ, truth, &current_cache->A);
    linear_backward(&current_layer->dW, &current_layer->db, input_grad, input, &current_layer->W,
                    &current_cache->dZ);
}

void layer_update(Layer *current_layer, const float learning_rate) {
    assert(current_layer != NULL && learning_rate > 0);
    mat_scaled_subtract(&current_layer->W, &current_layer->W, &current_layer->dW, learning_rate);
    mat_scaled_subtract(&current_layer->b, &current_layer->b, &current_layer->db, learning_rate);
    mat_zero(&current_layer->dW);
    mat_zero(&current_layer->db);
}