#ifndef LAYER_H
#define LAYER_H

#include "matrix.h"

/*
 * The parameters of one fully connected layer, and their gradients:
 * everything about the layer that does not depend on the batch.
 *
 * For a layer with n inputs and p neurons:
 *   Weights and dW are n x p; column j holds neuron j's weights.
 *   Bias and dB are 1 x p; element j is neuron j's bias.
 *
 * Weights and Bias persist for the whole of training and are changed
 * only by the update. dW and dB are overwritten by each backward pass
 * and always have the shapes of Weights and Bias.
 *
 * The values computed from a particular batch (Z, A and their
 * gradients) are kept separately, in a LayerCache with the same p.
 *
 * Create with layer_create and release with layer_free. Pass a Layer
 * by pointer: copying one copies the Matrix handles but not their
 * elements, so both copies would share the same memory.
 */
typedef struct {
    Matrix Weights;
    Matrix Bias;
    Matrix dW;
    Matrix dB;
} Layer;

/*
 * The values one layer computes for one batch, kept from the forward
 * pass for the backward pass, and the gradients with respect to them.
 *
 * For a batch of m examples and a layer of p neurons, all four are
 * m x p, one row per example:
 *   Z   the linear output, Input * Weights + Bias, before the activation
 *   A   the activation applied to Z; for the output layer this is P
 *   dZ  dL/dZ, written by the backward pass
 *   dA  dL/dA, the gradient arriving from the layer above, written
 *       there as its Input_Grads. Unused by the output layer, whose dZ
 *       comes directly from the targets.
 *
 * A LayerCache belongs to exactly one Layer, and its p must match that
 * layer's. It does not record which layer: the pairing is up to the
 * caller.
 *
 * Its shapes depend on m, so a different batch size needs a different
 * LayerCache, while the Layer stays the same.
 *
 * Create with cache_create and release with cache_free. Pass it by
 * pointer, for the same reason as Layer.
 */
typedef struct {
    Matrix Z;
    Matrix A;
    Matrix dZ;
    Matrix dA;
} LayerCache;


/*
 * Computes the linear part of one layer: Output = Input * Weights + Bias.
 * No activation is applied; the caller applies one afterwards if needed.
 * Used for every layer, hidden or output.
 *
 * Each row is one example, and each column of Weights is one neuron.
 * With m examples, n inputs per example and p neurons:
 *   Input is m x n, Weights is n x p, Bias is 1 x p,
 *   and Output must already be m x p.
 *
 * None of the matrices may be NULL or empty, and Output must not share
 * its memory with Input or Weights. Anything else is a bug in the
 * calling code and stops the program with an assertion.
 *
 * Afterwards, every element of Output has been overwritten:
 * Output[i][j] is the sum over k of Input[i][k] * Weights[k][j],
 * plus Bias[0][j]. Output does not need to be zeroed first.
 *
 * Input, Weights and Bias are not changed. No memory is allocated.
 */
void linear_forward(Matrix *Output, const Matrix *Input, const Matrix *Weights,
                    const Matrix *Bias);

/*
 * Computes the gradients for the linear part of one layer, given the
 * gradient arriving at its output. Used for every layer, hidden or
 * output.
 *
 * Output_Grads is dL/dZ: the gradient with respect to this layer's
 * linear output Z, BEFORE any activation. For a hidden layer, the caller
 * must first turn the gradient from the layer above (dL/dA) into dL/dZ
 * using the activation's derivative. For the sigmoid output layer with
 * mean_bce, it comes from mat_sigmoid_bce_grad.
 *
 * Input and Weights must be the same matrices this layer used in
 * linear_forward, with Weights not yet updated.
 *
 * With m examples, n inputs and p neurons:
 *   Input is m x n, Weights is n x p, Output_Grads is m x p,
 *   Weight_Grads must already be n x p (the shape of Weights),
 *   Bias_Grads must already be 1 x p (the shape of Bias),
 *   Input_Grads, if given, must already be m x n (the shape of Input).
 *
 * Input_Grads is optional: pass NULL to skip it. That is the usual
 * choice for the first layer, whose input is the data and has nothing
 * below it to pass a gradient to.
 *
 * Apart from Input_Grads, none of the matrices may be NULL or empty.
 * Weight_Grads must not share memory with Input or Output_Grads, and
 * Input_Grads must not share memory with Output_Grads or Weights.
 * Anything else is a bug in the calling code and stops the program
 * with an assertion.
 *
 * Afterwards, every element of the outputs has been overwritten:
 *   Weight_Grads = Input^T * Output_Grads
 *   Bias_Grads   = the column sums of Output_Grads
 *   Input_Grads  = Output_Grads * Weights^T   (dL/dInput, if requested)
 * For a layer above the first, Input_Grads is dL/dA for the layer
 * below it. None of the outputs need to be zeroed first.
 *
 * Input, Weights and Output_Grads are not changed. No memory is
 * allocated.
 */
void linear_backward(Matrix *Weight_Grads, Matrix *Bias_Grads, Matrix *Input_Grads,
                     const Matrix *Input, const Matrix *Weights,
                     const Matrix *Output_Grads);

/*
 * Runs the forward pass of one layer of sigmoid neurons:
 * P = sigmoid(X * W + b). This is linear_forward followed by the
 * sigmoid, applied to P in place.
 *
 * With m examples, n inputs and p neurons:
 *   X is m x n, W is n x p, b is 1 x p, and P must already be m x p.
 *
 * None of the matrices may be NULL or empty, and P must not share its
 * memory with X or W. Anything else is a bug in the calling code and
 * stops the program with an assertion.
 *
 * Afterwards, every element of P has been overwritten with the
 * probability for that example and neuron, between 0 and 1. The values
 * before the sigmoid (Z) are not kept, since backward_pass only needs P.
 *
 * X, W and b are not changed. No memory is allocated.
 */
void forward_pass(Matrix *P, const Matrix *X, const Matrix *W, const Matrix *b);

/*
 * Computes the gradients of the average binary cross-entropy loss with
 * respect to W and b, for a layer whose forward pass was forward_pass.
 *
 * ONLY valid when this is the output layer, its activation is the
 * sigmoid, and the loss is mean_bce. It relies on the simplified
 * gradient dL/dZ = (P - Truth) / m from mat_sigmoid_bce_grad.
 *
 * X and W must be the same matrices given to forward_pass, with W not
 * yet updated, P is what forward_pass produced from them, and Truth
 * holds the targets, 0 or 1. With m examples, n inputs and p neurons:
 *   X is m x n, W is n x p, P and Truth are m x p,
 *   dW must already be n x p (the shape of W),
 *   dB must already be 1 x p (the shape of b).
 *
 * None of the matrices may be NULL or empty. Anything else is a bug in
 * the calling code and stops the program with an assertion.
 *
 * Afterwards, every element of dW and dB has been overwritten with the
 * gradients for W and b. They do not need to be zeroed first. The
 * gradient with respect to X is not computed, so this function cannot
 * pass a gradient to a layer below; a network with hidden layers uses
 * mat_sigmoid_bce_grad and linear_backward directly instead.
 *
 * The caller applies the update, for example with mat_scaled_subtract.
 *
 * X, W, P and Truth are not changed. Allocates a temporary m x p matrix
 * for dL/dZ and frees it before returning.
 */
void backward_pass(Matrix *dW, Matrix *dB, const Matrix *X, const Matrix *W,
                   const Matrix *P, const Matrix *Truth);

/*
 * Creates a layer with n inputs and p neurons: Weights and dW are
 * n x p, Bias and dB are 1 x p, and every element starts at 0.
 *
 * n and p must both be at least 1; anything else stops the program
 * with an assertion.
 *
 * Weights are left at 0. Call layer_weights_init for random starting
 * weights, or fill them directly, for example for a gradient check.
 *
 * If an allocation fails, that field is returned as an empty matrix,
 * as with mat_init, and the first function given it stops with an
 * assertion.
 *
 * The caller owns the returned layer and must release it with
 * layer_free.
 */
Layer layer_create(int n, int p);

/*
 * Releases all four matrices of a layer and leaves each one empty.
 *
 * layer must not be NULL. Calling it again on the same layer is safe.
 */
void layer_free(Layer *layer);

/*
 * Creates the cache for one layer of p neurons on a batch of m
 * examples: Z, A, dZ and dA are all m x p, and every element starts
 * at 0.
 *
 * m and p must both be at least 1; anything else stops the program
 * with an assertion. p must match the p of the Layer this cache will
 * be used with.
 *
 * If an allocation fails, that field is returned as an empty matrix,
 * as with mat_init.
 *
 * The caller owns the returned cache and must release it with
 * cache_free.
 */
LayerCache cache_create(int m, int p);

/*
 * Releases all four matrices of a cache and leaves each one empty.
 *
 * cache must not be NULL. Calling it again on the same cache is safe.
 */
void cache_free(LayerCache *cache);

/*
 * Fills the layer's Weights with random values, uniformly distributed
 * between -1 and 1, so that its neurons start out different from each
 * other. Bias is not changed and normally stays at 0.
 *
 * Uses rand(): seed the generator once with srand before creating the
 * network, not between layers, so that each layer gets different values
 * and a run can be repeated exactly.
 *
 * layer must not be NULL, and its Weights must not be empty.
 */
void layer_weights_init(Layer *layer);

/*
 * Runs the forward pass of one hidden layer with ReLU activation:
 *   Z = Input * Weights + Bias,  then  A = ReLU(Z).
 *
 * Input is what this layer receives: the data X for the first layer,
 * or the previous layer's cache A for any later layer.
 *
 * With m examples, n inputs per example and p neurons in the layer:
 *   Input is m x n,
 *   the layer's Weights are n x p and its Bias is 1 x p,
 *   and the cache's Z and A must already be m x p.
 * The cache must be the one created for this layer, with the same p.
 *
 * None of the matrices may be NULL or empty. Anything else is a bug in
 * the calling code and stops the program with an assertion.
 *
 * Afterwards, every element of the cache's Z and A has been
 * overwritten. Both are kept: the backward pass needs Z for ReLU's
 * derivative, and A is the input to the next layer. The cache's dZ and
 * dA are not touched.
 *
 * Input and the layer are not changed. Input must still hold the same
 * values when this layer's backward pass runs, since the weight
 * gradient is computed from it. No memory is allocated.
 */
void hidden_forward(LayerCache *current_cache, const Matrix *Input, const Layer *current_layer);

#endif