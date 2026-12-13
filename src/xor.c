#include "xor.h"
#include "layer.h"
#include "loss_activations.h"
#include "matrix.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

Network xor_init(int h) {
    Network network = {.layer1 = layer_create(2, h),
                       .cache1 = cache_create(4, h),
                       .layer2 = layer_create(h, 1),
                       .cache2 = cache_create(4, 1)};
    layer_weights_init(&network.layer1, 1);
    layer_weights_init(&network.layer2, 1);
    return network;
}

float xor_forward(Network *network, const Matrix *input, const Matrix *truth) {
    assert(network != NULL && input != NULL && truth != NULL);
    hidden_forward(&network->cache1, &network->layer1, input);
    output_forward(&network->cache2, &network->layer2, &network->cache1.A);
    float loss = mean_bce(truth, &network->cache2.A);
    return loss;
}

void xor_backward(Network *network, const Matrix *input, const Matrix *truth) {
    assert(network != NULL && input != NULL && truth != NULL);
    output_backward(&network->layer2, &network->cache2, &network->cache1.dA, &network->cache1.A,
                    truth);
    hidden_backward(&network->layer1, &network->cache1, NULL, input);
}

void xor_update(Network *network, const float learning_rate) {
    assert(network != NULL && learning_rate > 0);
    layer_update(&network->layer1, learning_rate);
    layer_update(&network->layer2, learning_rate);
}

void xor_free(Network *network) {
    assert(network != NULL);
    layer_free(&network->layer1);
    cache_free(&network->cache1);
    layer_free(&network->layer2);
    cache_free(&network->cache2);
}

float xor_main(int h, unsigned int seed) {
    srand(seed);
    const float input_arr[] = {0, 0, 0, 1, 1, 0, 1, 1};
    const float truth_arr[] = {0, 1, 1, 0};
    Matrix input = mat_from_arr(4, 2, input_arr, ARRAY_LEN(input_arr));
    Matrix truth = mat_from_arr(4, 1, truth_arr, ARRAY_LEN(truth_arr));
    Network network = xor_init(h);
    const float learning_rate = 1;
    for (int i = 0; i < 500; i++) {
        float loss = xor_forward(&network, &input, &truth);
        xor_backward(&network, &input, &truth);
        xor_update(&network, learning_rate);
        if ((i + 1) % 100 == 0) {
            printf("Loss after forward pass %d is %g\n", (i + 1), loss);
        }
    }

    float final_loss = xor_forward(&network, &input, &truth);
    printf("\n%g %g %g %g\n", network.cache2.A.mat[0], network.cache2.A.mat[1],
           network.cache2.A.mat[2], network.cache2.A.mat[3]);
    printf("Final network loss is %g\n", final_loss);

    mat_free(&input);
    mat_free(&truth);
    xor_free(&network);

    return final_loss;
}