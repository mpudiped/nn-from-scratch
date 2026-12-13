#include "../src/loss_activations.h"
#include "test_grads.h"
#include "test_helpers.h"
#include "test_matlib.h"
#include "../src/xor.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    // Test Helper
    Counts final_counters = {.counter = 0, .fail_counter = 0};

    // Test Matrix Library
    Counts matlib = test_matlib();
    final_counters.counter += matlib.counter;
    final_counters.fail_counter += matlib.fail_counter;

    // Test Grads
    Counts grads = test_grads();
    final_counters.counter += grads.counter;
    final_counters.fail_counter += grads.fail_counter;

    // Test Xor Network Grads
    const unsigned int seed = 123123;
    srand(seed);
    Network xor_network = xor_init(4);
    mat_rand_uniform(&xor_network.layer1.b, 1);
    mat_rand_uniform(&xor_network.layer2.b, 1);
    Counts xor_grads = test_xor_grads(&xor_network);
    xor_free(&xor_network);
    final_counters.counter += xor_grads.counter;
    final_counters.fail_counter += grads.fail_counter;

    return final_counters.fail_counter > 0;
}