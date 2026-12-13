#ifndef LAYER_H
#define LAYER_H

#include "matrix.h"

/*
 * Conventions for this file: m = examples in the batch, n = inputs per example,
 * p = neurons in the layer. Every function asserts on NULL, empty or mismatched
 * matrices, overwrites its outputs completely (no zeroing needed), and allocates
 * nothing unless stated.
 */

/*
 * One layer's parameters and their gradients (independent of batch size).
 * W, dW: n x p (column j = neuron j's weights). b, db: 1 x p.
 * Pass by pointer: a copy shares the same element memory.
 */
typedef struct {
    Matrix W;
    Matrix b;
    Matrix dW;
    Matrix db;
} Layer;

/*
 * One layer's values for one batch, all m x p:
 *   Z = input W + b,  A = activation(Z),  dZ = dL/dZ,  dA = dL/dA.
 * dA is written by the layer above as its input_grad; unused by the output layer.
 * Depends on m, so a new batch size needs a new cache. Pass by pointer.
 */
typedef struct {
    Matrix Z;
    Matrix A;
    Matrix dZ;
    Matrix dA;
} LayerCache;

/*
 * output = input * weights + bias (no activation).
 * Shapes: input m x n, weights n x p, bias 1 x p, output m x p.
 * output must not alias input or weights.
 */
void linear_forward(Matrix *output, const Matrix *input, const Matrix *weights, const Matrix *bias);

/*
 * weights_grad = input^T output_grad,  bias_grad = colsum(output_grad),
 * input_grad = output_grad weights^T (skipped if NULL, e.g. for the first layer).
 * output_grad is dL/dZ, i.e. AFTER applying the activation's derivative.
 * Shapes: input m x n, weights/weights_grad n x p, output_grad m x p,
 *         bias_grad 1 x p, input_grad m x n.
 * Requires: same input and weights as the forward pass; weights not yet updated.
 */
void linear_backward(Matrix *weights_grad, Matrix *bias_grad, Matrix *input_grad,
                     const Matrix *input, const Matrix *weights, const Matrix *output_grad);

/*
 * Single-layer network (Phase 2): probs = sigmoid(input * weights + bias).
 * Shapes: input m x n, weights n x p, bias 1 x p, probs m x p.
 * Z is not kept.
 */
void forward_pass(Matrix *probs, const Matrix *input, const Matrix *weights, const Matrix *bias);

/*
 * Single-layer network (Phase 2): gradients of mean_bce for a sigmoid output.
 *   dZ = (probs - Truth) / m,  weights_grad = input^T dZ,  bias_grad = colsum(dZ).
 * Shapes: input m x n, weights/weights_grad n x p, probs/Truth m x p, bias_grad 1 x p.
 * Requires: forward_pass already run on the same input and weights.
 * Does not compute input_grad, so it can't feed a layer below.
 * Allocates and frees a temporary m x p dZ.
 */
void backward_pass(Matrix *weights_grad, Matrix *bias_grad, const Matrix *input,
                   const Matrix *weights, const Matrix *probs, const Matrix *Truth);

/*
 * Layer with W, dW n x p and b, db 1 x p, all zeros. Free with layer_free.
 * W stays 0 until layer_weights_init or a manual fill.
 */
Layer layer_create(int n, int p);

/* Frees all four matrices. Safe to call twice. */
void layer_free(Layer *layer);

/*
 * Cache with Z, A, dZ, dA all m x p, all zeros. Free with cache_free.
 * p must match the layer it is used with.
 */
LayerCache cache_create(int m, int p);

/* Frees all four matrices. Safe to call twice. */
void cache_free(LayerCache *cache);

/*
 * Fills W uniformly in [-a, a]; b is left at 0.
 * a must be greater than 0
 * Uses rand(): call srand once at program start, not per layer.
 */
void layer_weights_init(Layer *layer, int a);

/*
 * Hidden layer forward: Z = input W + b,  A = ReLU(Z).
 * input is X for the first layer, else the previous cache's A.
 * Shapes: input m x n, W n x p, b 1 x p, cache Z/A m x p.
 * Keep input unchanged until this layer's backward pass.
 */
void hidden_forward(LayerCache *current_cache, const Layer *current_layer, const Matrix *input);

/*
 * Hidden layer backward:
 *   dZ = dA ⊙ ReLU'(Z),  dW = input^T dZ,  db = colsum(dZ),  input_grad = dZ W^T.
 * Shapes: input m x n, W/dW n x p, db 1 x p, cache Z/dA/dZ m x p, input_grad m x n.
 * Requires: hidden_forward run on the same input; cache dA already filled by
 *           the layer above; W not yet updated.
 * input_grad: the previous cache's dA, or NULL for the first layer.
 * Does not update W or b.
 */
void hidden_backward(Layer *current_layer, LayerCache *current_cache, Matrix *input_grad,
                     const Matrix *input);

/*
 * Output layer forward: Z = input W + b,  A = sigmoid(Z) (probabilities).
 * input is the last hidden cache's A.
 * Shapes: input m x n, W n x p, b 1 x p, cache Z/A m x p.
 */
void output_forward(LayerCache *current_cache, const Layer *current_layer, const Matrix *input);

/*
 * Output layer backward, sigmoid + mean_bce only:
 *   dZ = (A - truth) / m,  dW = input^T dZ,  db = colsum(dZ),  input_grad = dZ W^T.
 * Shapes: input m x n, W/dW n x p, db 1 x p, cache A/dZ and truth m x p, input_grad m x n.
 * Requires: output_forward run on the same input; W not yet updated.
 * input_grad: the last hidden cache's dA. The cache's own dA is unused.
 * Does not update W or b.
 */
void output_backward(Layer *current_layer, LayerCache *current_cache, Matrix *input_grad,
                     const Matrix *input, const Matrix *truth);

/*
 * Updates weight and bias matrices for a layer then zeroes the gradient matrices:
 *  W = W - learning_rate * dW, b = b - learning_rate * db.
 * Shapes: W/dW n x p, b/db 1 x p.
 * Requires: W and b gradients to be computed from a backward pass on this layer.
 */
void layer_update(Layer *current_layer, float learning_rate);

#endif