#ifndef XOR_H
#define XOR_H

#include "layer.h"

/*
 * Two-layer XOR network: 2 inputs -> h ReLU neurons -> 1 sigmoid output.
 * layer1/cache1 are the hidden layer, layer2/cache2 the output layer.
 * Caches are sized for m = 4 (all four XOR examples in one batch).
 * Pass by pointer: a copy shares the same element memory.
 */
typedef struct {
    Layer layer1;
    LayerCache cache1;
    Layer layer2;
    LayerCache cache2;
} Network;

/*
 * Creates the network with h hidden neurons: W random in [-1, 1], b = 0.
 * Call srand first. Free with xor_free.
 * For a gradient check, overwrite every W and b by hand afterwards.
 */
Network xor_init(int h);

/*
 * Forward pass for both layers; returns mean_bce of the predictions.
 * Shapes: input 4 x 2, truth 4 x 1. Predictions are left in cache2.A.
 */
float xor_forward(Network *network, const Matrix *input, const Matrix *truth);

/*
 * Backward pass for both layers: fills dW and db of layer1 and layer2.
 * Requires: xor_forward just run on the same input, with no update since.
 * Does not update W or b.
 */
void xor_backward(Network *network, const Matrix *input, const Matrix *truth);

/*
 * W -= learning_rate * dW and b -= learning_rate * db for both layers,
 * then zeroes the gradients. Call after xor_backward.
 */
void xor_update(Network *network, const float learning_rate);

/* Frees both layers and both caches. Safe to call twice. */
void xor_free(Network *network);

/*
 * Seeds rand, trains an h-neuron network for 500 steps at learning rate 1,
 * prints the loss every 100 steps and the final predictions, and returns the
 * final loss. A final loss near 0.347, 0.477 or 0.693 means the run got stuck.
 */
float xor_main(int h, unsigned int seed);

#endif